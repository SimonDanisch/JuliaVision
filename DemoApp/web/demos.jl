using ColorTypes: Gray, RGB, red, green, blue
using GeometryBasics: Point2f, Point3f, Vec3f
using FileIO: load
using Adapt: @adapt_structure
import KernelAbstractions as KA
using Hikari, Mantle, NeuralLUTRunner, DepthAnythingRunner, OIDNRunner, UVDocRunner

include("hikari_studio.jl")

const STUDIO_EYE = Point3f(0, -12, 5.5)
const STUDIO_TARGET = Point3f(0, 0, 0.9)
const STUDIO_FOV = 30f0

function studio_film(device, resolution=256; eye=STUDIO_EYE, target=STUDIO_TARGET, fov=STUDIO_FOV)
    dimensions = resolution isa Integer ? (resolution, resolution) : resolution
    film = Hikari.Film(device, Hikari.Film(Point2f(dimensions...)))
    camera = Hikari.PerspectiveCamera(eye, target, film; up=Vec3f(0, 0, 1), fov)
    return film, camera
end

# Give the stock guide pass the same camera storage as the path tracer.
struct StudioGuideCamera{T}
    storage::T
end
@adapt_structure StudioGuideCamera
@inline Hikari.generate_ray(camera::StudioGuideCamera, sample::Hikari.CameraSample) =
    Hikari.generate_ray(@inbounds(camera.storage[1]), sample)

function studio_camera_matrices(camera)
    projective = camera.core
    core = projective.core
    transform = core.camera_to_world
    start = fieldoffset(typeof(camera), 1) + fieldoffset(typeof(projective), 1) +
            fieldoffset(typeof(core), 1)
    return (; world=start + fieldoffset(typeof(transform), 1),
              view=start + fieldoffset(typeof(transform), 2))
end

function record_hikari_camera_reset!(c, device, integrator, camera)
    reset = length(c.steps)
    Mantle.update!(integrator.perrun.camera, camera)
    upload = only(first(c.steps[reset+1].args))
    @assert upload["op"] == "write"
    # Validate that the browser's two matrix writes address this camera.
    matrices = studio_camera_matrices(camera)
    packed = read(joinpath(c.root, upload["data"].file))
    transform = camera.core.core.camera_to_world
    for (offset, matrix) in zip(matrices, (transform.m, transform.inv_m))
        @assert packed[offset+1:offset+64] == reinterpret(UInt8, collect(vec(matrix)))
    end
    Hikari.clear!(integrator)
    Mantle.update!(integrator.perrun.sample_idx, Int32(0))
    Mantle.flush!(device)
    return (; reset, matrices)
end

function prepare_hikari_motion!(scene, film, camera, integrator; exposure)
    sample!() = Hikari.render!(integrator, scene, film, camera; samples=1, finalize_framebuffer=false)
    function pixels!()
        Hikari.finalize_film!(integrator, film)
        return Hikari.postprocess!(film; exposure, wait=false)
    end
    # Build these plans on the same device as the full film. The scene and
    # its shaders are shared. Each film owns its accumulators and projection.
    sample!()
    Array(pixels!())
    return (; sample!, pixels!)
end

function hikari(c, device; scene_builder=StudioLogo.scene, eye=STUDIO_EYE, target=STUDIO_TARGET,
                fov=STUDIO_FOV, min_eye_radius=0f0, camera_exclusion_box=nothing,
                max_depth=24, has_infinite_lights=false, sensor=nothing,
                denoise_tilesize=HIKARI_RESOLUTION, first_denoise_samples=4, exposure=1f0)
    scene = scene_builder(device)
    film, camera = studio_film(device, HIKARI_RESOLUTION; eye, target, fov)
    integrator = Hikari.VolPath(; samples=1, max_depth)
    sensor === nothing || (integrator.sensor = sensor)
    motion_film, motion_camera = studio_film(device, HIKARI_MOTION_RESOLUTION; eye, target, fov)
    # A short path keeps the preview responsive even when the full graph
    # schedules many late bounces for a participating medium.
    motion_integrator = Hikari.VolPath(; samples=1, max_depth=min(max_depth, 8))
    sensor === nothing || (motion_integrator.sensor = sensor)
    denoiser = nothing
    try
        sample!() = Hikari.render!(integrator, scene, film, camera; samples=1, finalize_framebuffer=false)
        sample!()
        Hikari.finalize_film!(integrator, film)
        frame!(c, Hikari.postprocess!(film; exposure, wait=false); channels=4, samples=1)
        motion_passes = prepare_hikari_motion!(scene, motion_film, motion_camera, motion_integrator; exposure)

        denoiser = OIDNRunner.OIDNDenoiser(; backend=device, precision=Float32, tilesize=denoise_tilesize)
        _, _, denoise_tiles = OIDNRunner.tileplan(denoiser, size(film.framebuffer)...)
        filtered = similar(film.framebuffer)
        camera_ref = integrator.perrun.camera
        guide_camera = StudioGuideCamera(Mantle.storage(camera_ref))
        guides!() = Hikari.launch_single_ray_guides!(film, scene, guide_camera; has_infinite_lights)
        guides!()
        OIDNRunner.prepare_denoise!(denoiser, filtered, film.framebuffer, film.albedo, film.normal;
                                   clean_aux=true)
        function pixels!(denoise)
            Hikari.finalize_film!(integrator, film)
            if denoise
                OIDNRunner.denoise!(denoiser, filtered, film.framebuffer, film.albedo, film.normal; clean_aux=true)
                copyto!(film.framebuffer, filtered)
            end
            return Hikari.postprocess!(film; exposure, wait=false)
        end
        # Build the plans and initialize readback before recording repeatable passes.
        for _ in 2:first_denoise_samples
            sample!()
        end
        image = frame!(c, pixels!(true); channels=4, samples=first_denoise_samples)
        marker = length(c.steps) + 1
        push!(c.steps, (; name="camera", args=nothing))
        (; reset, matrices) = record_hikari_camera_reset!(c, device, integrator, camera)
        sample = length(c.steps)
        sample!()
        Mantle.flush!(device)
        guides = length(c.steps)
        guides!()
        Mantle.flush!(device)
        preview = length(c.steps)
        frame!(c, pixels!(false); channels=4)
        denoise = length(c.steps)
        frame!(c, pixels!(true); channels=4)
        last = length(c.steps)
        motion_reset = record_hikari_camera_reset!(c, device, motion_integrator, motion_camera)
        motion_passes.sample!()
        frame!(c, motion_passes.pixels!(); channels=4)
        motion = (; motion_reset..., last=length(c.steps))
        c.steps[marker] = (; name="camera", args=(; reset, sample, guides, preview, denoise,
            last, motion, matrices, eye=Tuple(eye), target=Tuple(target), fov,
            min_eye_radius, camera_exclusion_box, initial_samples=first_denoise_samples,
            first_denoise_samples, denoise_tiles=length(denoise_tiles)))
        @assert all(step -> step.name in ("submit", "runGraph", "finish", "readBuffer", "frame"),
                    @view c.steps[reset+1:end])
        return image
    finally
        close(motion_integrator)
        Hikari.free!(motion_film)
        close(integrator)
        denoiser === nothing || OIDNRunner.release!(denoiser)
        Hikari.free!(film)
    end
end

function sample_image(path, longest)
    image = load(path)
    h, w = size(image)
    scale = min(1, longest / max(h, w))
    rows = range(1, h; length=max(1, round(Int, h * scale)))
    cols = range(1, w; length=max(1, round(Int, w * scale)))
    return RGB{Float32}.(image[round.(Int, rows), round.(Int, cols)])
end

sample_photo(name, longest=448) =
    sample_image(joinpath(@__DIR__, "..", "..", "media", "qwenimage", name * ".jpg"), longest)

function neurallut(c, device)
    sample = sample_photo("fox")
    PNGFiles.save(joinpath(c.root, "neurallut.png"), sample)
    model = NeuralLUTRunner.neurallut(; backend=device)
    image = KA.allocate(device, RGB{Float32}, size(sample))
    output = similar(image)
    input!(c, device, image, sample)
    NeuralLUTRunner.grade!(model, output, image)
    return frame!(c, output; channels=3)
end

function depthanything(c, device)
    sample = sample_photo("harbor")
    PNGFiles.save(joinpath(c.root, "depth.png"), sample)
    model = DepthAnythingRunner.depthanything(; backend=device)
    image = KA.allocate(device, RGB{Float32}, size(sample))
    input!(c, device, image, sample)
    depth = DepthAnythingRunner.depthmap!(model, image)
    values = frame!(c, reshape(depth, size(depth, 1), size(depth, 2)); channels=1, display=reverse(size(sample)))
    lo, hi = extrema(values)
    return Gray{Float32}.((values .- lo) ./ max(hi - lo, eps(Float32)))
end

function denoise_sample()
    device = Mantle.Device()
    scene = StudioLogo.scene(device)
    film, camera = studio_film(device)
    integrator = Hikari.VolPath(; samples=1, max_depth=24)
    try
        Hikari.launch_single_ray_guides!(film, scene, camera; has_infinite_lights=false)
        Hikari.render!(integrator, scene, film, camera; samples=4)
        preview = Array(Hikari.postprocess!(film))
        return (; preview, color=Array(film.framebuffer), albedo=Array(film.albedo),
                normal=Array(film.normal))
    finally
        close(integrator)
        Hikari.free!(film)
    end
end

function denoise(c, device)
    sample = denoise_sample()
    PNGFiles.save(joinpath(c.root, "oidn.png"), sample.preview)
    film, _ = studio_film(device)
    denoiser = OIDNRunner.OIDNDenoiser(; backend=device, precision=Float32, tilesize=256)
    color = Mantle.devicearray(device, sample.color)
    try
        copyto!(film.albedo, sample.albedo)
        copyto!(film.normal, sample.normal)
        OIDNRunner.denoise!(denoiser, film.framebuffer, color, film.albedo, film.normal; clean_aux=true)
        return frame!(c, Hikari.postprocess!(film; wait=false); channels=4)
    finally
        OIDNRunner.release!(denoiser)
        Hikari.free!(film)
    end
end

function curved_invoice()
    path = joinpath(@__DIR__, "..", "..", "PPDocLayoutRunner", "test", "invoice.png")
    flat = load(path)
    h, w = size(flat)
    height, width = 1024, 768
    return map(CartesianIndices((width, height))) do ij
        x, y = Tuple(ij)
        v = (y - 1) / (height - 1)
        margin = 0.025 + 0.03v
        u = ((x - 1) / (width - 1) - margin) / (1 - 2margin)
        0 <= u <= 1 || return RGB{Float32}(0.18, 0.20, 0.22)
        bend = 0.075sinpi(u) + 0.02u
        t = (v - 0.035 - bend) / 0.84
        0 <= t <= 1 || return RGB{Float32}(0.18, 0.20, 0.22)
        sy, sx = 1 + (h - 1) * t, 1 + (w - 1) * u
        iy, ix = floor(Int, sy), floor(Int, sx)
        fy, fx = sy - iy, sx - ix
        p00, p01 = flat[iy, ix], flat[iy, min(ix + 1, w)]
        p10, p11 = flat[min(iy + 1, h), ix], flat[min(iy + 1, h), min(ix + 1, w)]
        values = map((red, green, blue)) do channel
            mix(a, b, f) = (1 - f) * Float32(channel(a)) + f * Float32(channel(b))
            (1 - fy) * mix(p00, p01, fx) + fy * mix(p10, p11, fx)
        end
        return RGB{Float32}(values...)
    end
end

function flatten_document(c, device)
    paper = curved_invoice()
    PNGFiles.save(joinpath(c.root, "uvdoc.png"), permutedims(paper))
    model = UVDocRunner.uvdoc(; backend=device)
    try
        page = UVDocRunner.pageinput!(model, size(paper))
        pixels = Mantle.storage(page.pixels)
        input!(c, device, pixels, paper; xfirst=true)
        UVDocRunner.unwarp!(model, page)
        return frame!(c, Mantle.storage(page.output); channels=3, xfirst=true)
    finally
        close(model)
    end
end

const DEMOS = map(DEMO_CATALOG[1:end-1], (hikari, neurallut, depthanything, denoise, flatten_document),
    (512<<20, 32<<20, 224<<20, 96<<20, 128<<20)) do demo, run, memory
    (; demo..., run, memory)
end
