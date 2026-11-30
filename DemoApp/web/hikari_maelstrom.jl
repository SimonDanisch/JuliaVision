# Average each group of source voxels so the exported whitewater keeps its
# integrated volume fraction. A power-of-two reduction keeps each source leaf
# within one destination leaf.
function fluid_tree(buckets, lo, voxel, device)
    origins = sort!(collect(keys(buckets)); by=Tuple)
    filter!(origin -> any(!iszero, buckets[origin]), origins)
    values = Vector{Float32}(undef, 512length(origins))
    for (i, origin) in enumerate(origins)
        copyto!(values, 512(i - 1) + 1, buckets[origin], 1, 512)
    end
    compact = Hikari.NanoTree(Mantle.devicearray(device, origins), Mantle.devicearray(device, values),
        lo, voxel; backend=device)
    return Hikari.NanoTree(Array(compact.words), compact.upper, compact.lower, compact.leaf, compact.uppers,
        compact.lowers, compact.leaves, compact.roottiles, compact.lo, compact.voxel,
        compact.background, compact.imin, compact.imax)
end

function compact_fluid_grid(tree, voxel, device)
    factor = round(Int, voxel / tree.voxel)
    factor in (1, 2, 4, 8) && isapprox(factor * tree.voxel, voxel) && iszero(tree.background) ||
        throw(ArgumentError("Expected an aligned, zero-background Maelstrom field at $voxel m or a finer divisor"))
    words = Array(tree.words)
    if factor == 1
        return Hikari.NanoTree(words, tree.upper, tree.lower, tree.leaf, tree.uppers, tree.lowers,
            tree.leaves, tree.roottiles, tree.lo, tree.voxel, tree.background, tree.imin, tree.imax)
    end
    buckets = Dict{GeometryBasics.Vec{3,Int32},Vector{Float32}}()
    invvolume = Float32(inv(factor^3))
    for leaf in 0:Int(tree.leaves)-1
        at = tree.leaf + leaf * Hikari.NT_LEAF_WORDS
        source = GeometryBasics.Vec{3,Int32}(ntuple(i -> reinterpret(Int32, words[at+i]), 3))
        reduced = fld.(source, factor)
        origin = GeometryBasics.Vec{3,Int32}((reduced .>> 3) .<< 3)
        x0, y0, z0 = reduced - origin
        bucket = get!(() -> zeros(Float32, 512), buckets, origin)
        @inbounds for x in 0:7, y in 0:7, z in 0:7
            value = reinterpret(Float32, words[at + Hikari.NT_LEAF_VALUES + 64x + 8y + z + 1])
            bucket[64(x0 + x ÷ factor) + 8(y0 + y ÷ factor) + z0 + z ÷ factor + 1] += value * invvolume
        end
    end
    return fluid_tree(buckets, tree.lo, voxel, device)
end

function fluid_scattering(device, terms...)
    reference = first(terms)[1]
    buckets = Dict{GeometryBasics.Vec{3,Int32},Vector{Float32}}()
    for (field, radius, anisotropy) in terms
        isapprox(field.voxel, reference.voxel) && isapprox(field.lo, reference.lo) ||
            throw(ArgumentError("Whitewater fields require the same grid transform"))
        coefficient = Float32((1 - anisotropy) * 1.5 / radius)
        for leaf in 0:Int(field.leaves)-1
            at = field.leaf + leaf * Hikari.NT_LEAF_WORDS
            origin = GeometryBasics.Vec{3,Int32}(ntuple(i -> reinterpret(Int32, field.words[at+i]), 3))
            bucket = get!(() -> zeros(Float32, 512), buckets, origin)
            @inbounds for i in 1:512
                bucket[i] += coefficient * reinterpret(Float32, field.words[at + Hikari.NT_LEAF_VALUES + i])
            end
        end
    end
    return fluid_tree(buckets, reference.lo, reference.voxel, device)
end

function maelstrom_demo(frame, mesher)
    recipe = Module(gensym(:MaelstromMesher))
    Base.include(recipe, mesher)
    native = Mantle.Device()
    grid(name, voxel) = compact_fluid_grid(Hikari.load_nanotree(joinpath(frame, name * ".nvdb")), voxel, native)
    water, foam = grid("water", 0.2f0), grid("foam", 0.05f0)
    bubbles, spray = grid("bubbles", 0.05f0), grid("spray", 0.05f0)
    lo, hi = Point3f(-15, -15, -18), Point3f(15, 15, 3)
    bounds = Hikari.Bounds3(lo, hi)
    foam_term = (foam, 2.5f-4, 0.85f0)
    # Trilinear interpolation is linear. Bake each medium's summed scattering
    # into one field so the shader performs a single lookup per sample.
    underwater = fluid_scattering(native, (bubbles, 1f-3, 0.85f0), foam_term)
    above_water = fluid_scattering(native, foam_term, (spray, 2f-4, 0.87f0))
    inside = Hikari.WaterMedium(Hikari.Seawater(); air=((underwater, 1.5f0, 0f0),),
        bounds, cell=0.3f0, backend=native)
    over = Hikari.WaterMedium(nothing; air=((above_water, 1.5f0, 0f0),),
        bounds, cell=0.3f0, ior=1f0, backend=native)
    interface = Hikari.MediumInterface(Hikari.Dielectric(; ior=1.34f0, roughness=0.01f0,
        remap_roughness=false); inside, outside=over, shadows=1.34f0)
    surface = Hikari.LevelSetSurface(interface, water; iso=0.5f0, rising=true,
        region=Hikari.Cylinder(Point2f(0), 13.8f0, -16f0))
    # The browser uses portable triangle traversal. Reuse the film's dual
    # contour mesher at build time on the saved water field.
    mesh = Base.invokelatest(recipe.nanomesh, surface; device=native)
    function scene(device)
        world = Hikari.Scene(; backend=device, hw_accel=false)
        extent = Vec3f(hi - lo)
        push!(world, normal_mesh(Rect3f(lo, extent)), Hikari.MediumInterface(Hikari.NullMaterial(); inside=over))
        push!(world, mesh, interface)
        lights = Hikari.sunsky_to_envlight(; direction=Vec3f(0.35, 0.65, 0.7), intensity=1f0, turbidity=3f0)
        foreach(light -> push!(world, light), lights)
        Hikari.sync!(world)
        return world
    end
    run = (c, device) -> hikari(c, device; scene_builder=scene, eye=Point3f(0, -14, 9),
        target=Point3f(0, 0, -1.3), fov=33f0, max_depth=32,
        has_infinite_lights=true, camera_exclusion_box=(Tuple(lo), Tuple(hi)), denoise_tilesize=256)
    return (; id="hikari-maelstrom", memory=768<<20, run)
end
