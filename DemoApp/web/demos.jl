using ColorTypes: Gray, RGB, red, green, blue
using GeometryBasics: Point2f, Point3f, Vec3f
using FileIO: load
import KernelAbstractions as KA
using Hikari, Mantle, NeuralLUTRunner, DepthAnythingRunner, OIDNRunner, UVDocRunner

include("hikari_studio.jl")

function studio_film(device)
    film = Hikari.Film(device, Hikari.Film(Point2f(256, 256)))
    camera = Hikari.PerspectiveCamera(Point3f(0, -12, 5.5), Point3f(0, 0, 0.9), film;
                                     up=Vec3f(0, 0, 1), fov=30f0)
    return film, camera
end

function hikari(c, device)
    scene = StudioLogo.scene(device)
    film, camera = studio_film(device)
    integrator = Hikari.VolPath(; samples=1, max_depth=24)
    denoiser = OIDNRunner.OIDNDenoiser(; backend=device, precision=Float32, tilesize=256)
    filtered = similar(film.framebuffer)
    try
        Hikari.launch_single_ray_guides!(film, scene, camera; has_infinite_lights=false)
        OIDNRunner.prepare_denoise!(denoiser, filtered, film.framebuffer, film.albedo, film.normal;
                                   clean_aux=true)
        function denoised_frame(samples)
            for _ in 1:samples
                Hikari.render!(integrator, scene, film, camera; samples=1, finalize_framebuffer=false)
            end
            Hikari.finalize_film!(integrator, film)
            OIDNRunner.denoise!(denoiser, filtered, film.framebuffer, film.albedo, film.normal; clean_aux=true)
            copyto!(film.framebuffer, filtered)
            pixels = Hikari.postprocess!(film; wait=false)
            return frame!(c, pixels; channels=4, samples=Int(film.iteration_index[]))
        end
        denoised_frame(4)
        Mantle.waitidle(device)
        start = length(c.steps)
        image = denoised_frame(10)
        push!(c.steps, (; name="repeat", args=(; start, samples=10)))
        return image
    finally
        close(integrator)
        OIDNRunner.release!(denoiser)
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
    (176<<20, 32<<20, 224<<20, 96<<20, 128<<20)) do demo, run, memory
    (; demo..., run, memory)
end
