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

function maelstrom_demo(frame, chop_file::AbstractString; denoise_tilesize=384)
    recipe = Module(gensym(:MaelstromChop))
    Base.include(recipe, chop_file)
    return Base.invokelatest(maelstrom_demo, frame, recipe; denoise_tilesize)
end

function maelstrom_demo(frame, recipe::Module; denoise_tilesize=384)
    native = Mantle.Device()
    grid(name, voxel) = compact_fluid_grid(Hikari.load_nanotree(joinpath(frame, name * ".nvdb")), voxel, native)
    water = Hikari.load_nanotree(joinpath(frame, "water.nvdb"))
    foam = grid("foam", 0.05f0)
    bubbles, spray = grid("bubbles", 0.05f0), grid("spray", 0.05f0)
    metadata = JSON3.read(read(joinpath(frame, "ready.json"), String))
    optics = metadata.provenance.optics
    lo, hi = Point3f(metadata.provenance.bounds.low...), Point3f(metadata.provenance.bounds.high...)
    deep = lo[3]
    bounds = Hikari.Bounds3(lo, hi)
    foam_term = (foam, Float32(optics.foamradius), Float32(optics.foamg))
    # Trilinear interpolation is linear. Bake each medium's summed scattering
    # into one field so the shader performs a single lookup per sample.
    underwater = fluid_scattering(native, (bubbles, Float32(optics.bubbleradius), Float32(optics.bubbleg)), foam_term)
    above_water = fluid_scattering(native, foam_term, (spray, Float32(optics.sprayradius), Float32(optics.sprayg)))
    inside = Hikari.WaterMedium(Hikari.Seawater(); air=((underwater, 1.5f0, 0f0),),
        bounds, cell=0.3f0, backend=native)
    over = Hikari.WaterMedium(nothing; air=((above_water, 1.5f0, 0f0),),
        bounds, cell=0.3f0, ior=1f0, backend=native)
    chop = recipe.Chop(native; tile=4f0, λmin=0.06f0, λmax=0.2f0,
        slope=0.1f0, wind=0.4f0, spread=2, seed=31)
    displacement = Hikari.Texture(recipe.heights(chop, Float32(metadata.time); n=512))
    dielectric = Hikari.Dielectric(; ior=1.34f0, roughness=0.01f0, displacement, remap_roughness=false)
    interface = Hikari.MediumInterface(dielectric; inside, outside=over, shadows=1.34f0)
    surface = Hikari.LevelSetSurface(interface, water; iso=0.5f0, rising=true,
        region=Hikari.Cylinder(Point2f(0), Float32(metadata.provenance.within), deep + 0.5f0),
        tile=chop.tile)
    air_top = Point3f(hi[1], hi[2], 3f0)
    function scene(device)
        world = Hikari.Scene(; backend=device, procedural=true)
        extent = Vec3f(air_top - lo)
        push!(world, normal_mesh(Rect3f(lo, extent)), Hikari.MediumInterface(Hikari.NullMaterial(); inside=over))
        push!(world, surface)
        floor = normal_mesh(Rect3f(Point3f(-200, -200, deep - 0.15f0), Vec3f(400, 400, 0.1f0)))
        push!(world, floor, Hikari.Diffuse(; color=(0.02f0, 0.025f0, 0.025f0)))
        lights = Hikari.sunsky_to_envlight(; direction=Vec3f(0.35, -0.6, 0.7),
            intensity=1f0, turbidity=3f0, below_horizon=:horizon)
        foreach(light -> push!(world, light), lights)
        Hikari.sync!(world)
        return world
    end
    run = (c, device) -> hikari(c, device; scene_builder=scene, eye=Point3f(0, -14, 9),
        target=Point3f(0, 0, -1.3), fov=33f0, max_depth=32,
        has_infinite_lights=true, camera_exclusion_box=(Tuple(lo), Tuple(air_top)), denoise_tilesize,
        first_denoise_samples=14, denoise_every=denoise_tilesize == HIKARI_RESOLUTION ? 1 : 10,
        exposure=4f0)
    return (; id="hikari-maelstrom", memory=896<<20, run)
end
