function breeze_demo(volume::AbstractString)
    if open(io -> read(io, 8), volume) == codeunits("NanoVDB0")
        return breeze_demo(breeze_medium(volume))
    end
    cloud = mktempdir() do dir
        # RayDemo's original export is a legacy zlib-compressed NanoVDB
        # buffer. Rewrap the original nodes using Hikari's current file format.
        compressed = read(volume)
        bytes2hex(sha256(compressed)) ==
            "4e34ad39c9e8c6e7f314db7a9915024963933088f3e7df3efcc72914a2d28664" ||
            error("Use RayDemo's original BOMEX export or a standard NanoVDB file")
        buffer = Hikari.decompress_nanovdb(compressed)
        metadata = Hikari.extract_nanovdb_metadata(buffer)
        header_size = Hikari.NANOVDB_GRIDDATA_SIZE + Hikari.TREEDATA_SIZE
        nodes = @view buffer[header_size+1:end]
        offsets = (; leaf_offset=metadata.leaf_offset - header_size,
            lower_offset=metadata.lower_offset - header_size,
            upper_offset=metadata.upper_offset - header_size,
            root_offset=metadata.root_offset - header_size)
        file = joinpath(dir, "bomex.nvdb")
        Hikari.save_nanovdb(file, nodes, merge(metadata, offsets))
        breeze_medium(file)
    end
    return breeze_demo(cloud)
end

function breeze_medium(volume)
    return Hikari.NanoVDBMedium(volume;
        σ_a=Hikari.RGBSpectrum(0f0), σ_s=Hikari.RGBSpectrum(1500f0),
        majorant_res=GeometryBasics.Vec3i(64, 64, 64), g=0.8f0)
end

function breeze_demo(cloud::Hikari.NanoVDBMedium)
    # Match the sky and camera from RayDemo/Volumes/cloud_bomex.jl.
    lo, hi = cloud.bounds.p_min, cloud.bounds.p_max
    extent = Vec3f(hi - lo)
    function scene(device)
        world = Hikari.Scene(; backend=device, hw_accel=false)
        boundary = GeometryBasics.normal_mesh(GeometryBasics.Rect3f(lo, extent))
        push!(world, boundary, Hikari.MediumInterface(Hikari.NullMaterial(); inside=cloud))
        lights = Hikari.sunsky_to_envlight(; direction=Vec3f(1, 2, 8),
            intensity=2f0, turbidity=3f0, below_horizon=:horizon)
        foreach(light -> push!(world, light), lights)
        Hikari.sync!(world)
        return world
    end
    eye = Point3f(extent .* Vec3f(0.5, 0.5, -0.4))
    target = Point3f(0, 0, extent[3])
    sensor = Hikari.PixelSensor(; iso=100, whitebalance=6500)
    run = (c, d) -> hikari(c, d; scene_builder=scene, eye, target, fov=31f0,
        max_depth=100, has_infinite_lights=true, sensor, first_denoise_samples=14,
        camera_exclusion_box=(Tuple(lo), Tuple(hi)))
    return (; id="hikari-breeze", memory=768<<20, run)
end
