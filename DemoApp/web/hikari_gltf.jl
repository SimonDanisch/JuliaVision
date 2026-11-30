import ImageFiltering, Makie, MeshIO, RayMakie
import GeometryBasics

function resize_preview_textures!(asset)
    haskey(asset, :materials) || return asset
    lowpass = ImageFiltering.KernelFactors.gaussian((0.8, 0.8))
    for material in values(asset[:materials]), entry in values(material)
        entry isa AbstractDict || continue
        img = get(entry, "image", nothing)
        img isa AbstractMatrix || continue
        while maximum(size(img)) > 1024
            img = ImageFiltering.imfilter(img, lowpass)[1:2:end, 1:2:end]
        end
        entry["image"] = img
    end
    return asset
end

gltf_preview_asset(path::AbstractString) = gltf_preview_asset(load(path))

function gltf_preview_asset(asset::GeometryBasics.MetaMesh)
    resize_preview_textures!(asset)
    positions = GeometryBasics.coordinates(asset)
    (isempty(positions) || isempty(GeometryBasics.faces(asset))) &&
        throw(ArgumentError("The model contains no triangles"))
    lo = Point3f(ntuple(i -> minimum(p -> p[i], positions), 3))
    hi = Point3f(ntuple(i -> maximum(p -> p[i], positions), 3))
    extent = maximum(hi - lo)
    isfinite(extent) && extent > 0 || throw(ArgumentError("The model has invalid bounds"))
    center = Vec3f((lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2, lo[3])
    scale = 3.6f0 / extent
    transform = Hikari.translate(Vec3f(0, 0, 0.015f0)) *
                Hikari.scale(scale, scale, scale) * Hikari.translate(-center)

    return asset, transform.m
end

function gltf_studio(device, path)
    asset, transform = gltf_preview_asset(path)
    world = Hikari.Scene(; backend=device, hw_accel=false)
    push!(world, StudioLogo.cove(), Hikari.Principled(; base_color=(0.17, 0.16, 0.15), roughness=0.45))
    StudioLogo.light_panels!(world)
    key = StudioLogo.panel((-3.2, -5, 4.6), (4, 0, 0), (0, 0, 4))
    push!(world, key, Hikari.Emission(; color=(1, 0.95, 0.88), strength=18f0, two_sided=true);
          visibility=Hikari.Visibility(; camera=false))
    # Use the same embedded material and texture handling as a RayMakie mesh plot.
    plot = Makie.mesh!(Makie.Scene(), asset)
    RayMakie.push_to_scene(asset, world, plot, nothing, nothing, nothing, nothing,
                           nothing, transform, nothing)
    Hikari.sync!(world)
    return world
end

function gltf_demo(preset, source_dir)
    path = joinpath(source_dir, preset.model * ".glb")
    isfile(path) || throw(ArgumentError("Missing GLB scene: $path"))
    run = (c, device) -> hikari(c, device; scene_builder=d -> gltf_studio(d, path),
                                eye=Point3f(preset.eye), target=Point3f(preset.target))
    return (; id=preset.id, memory=576<<20, run)
end
