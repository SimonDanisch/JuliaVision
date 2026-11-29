using ColorTypes: Gray, RGB, red, green, blue
using GeometryBasics: Point2f, Point3f, Vec3f
using FileIO: load
import KernelAbstractions as KA
using Hikari, Mantle, NeuralLUTRunner, DepthAnythingRunner, OIDNRunner, UVDocRunner
using Random: Xoshiro, randn

include("hikari_studio.jl")

function hikari(c, device)
    scene = StudioLogo.scene(device)
    film = Hikari.Film(device, Hikari.Film(Point2f(256, 256)))
    camera = Hikari.PerspectiveCamera(Point3f(0, -12, 5.5), Point3f(0, 0, 0.9), film;
                                     up=Vec3f(0, 0, 1), fov=30f0)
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

function denoise(c, device)
    sample = sample_photo("fox", 256)
    rng = Xoshiro(42)
    noisy = map(sample) do px
        values = map((red(px), green(px), blue(px))) do channel
            return clamp(channel + (0.02f0 + 0.16f0 * sqrt(channel)) * randn(rng, Float32), 0f0, 1f0)
        end
        return RGB{Float32}(values...)
    end
    PNGFiles.save(joinpath(c.root, "oidn.png"), noisy)
    color = Mantle.devicearray(device, noisy)
    albedo = Mantle.devicearray(device, sample)
    normal = Mantle.devicearray(device, fill(RGB{Float32}(0, 0, 1), size(sample)))
    output = similar(color)
    denoiser = OIDNRunner.OIDNDenoiser(; backend=device, precision=Float32)
    frame!(c, color; channels=3)
    OIDNRunner.denoise!(denoiser, output, color, albedo, normal; clean_aux=true, scale=1f0)
    return map(frame!(c, output; channels=3)) do px
        RGB{Float32}(clamp(red(px), 0f0, 1f0), clamp(green(px), 0f0, 1f0), clamp(blue(px), 0f0, 1f0))
    end
end

function flatten_document(c, device)
    path = joinpath(@__DIR__, "..", "..", "PPDocLayoutRunner", "test", "invoice.png")
    flat = sample_image(path, 320)
    height, width = size(flat)
    # Curve the printed lines in the sample while keeping the page edges in view.
    paper = [flat[clamp(y - round(Int, 15 * sinpi(x / width)), 1, height), x]
             for x in 1:width, y in 1:height]
    PNGFiles.save(joinpath(c.root, "uvdoc.png"), permutedims(paper))
    model = UVDocRunner.uvdoc(; backend=device)
    try
        page = UVDocRunner.pageinput!(model, size(paper))
        pixels = Mantle.storage(page.pixels)
        input!(c, device, pixels, paper; xfirst=true)
        frame!(c, pixels; channels=3, xfirst=true)
        UVDocRunner.unwarp!(model, page)
        return frame!(c, Mantle.storage(page.output); channels=3, xfirst=true)
    finally
        close(model)
    end
end

const DEMOS = map(DEMO_CATALOG[1:end-1], (hikari, neurallut, depthanything, denoise, flatten_document),
    (256<<20, 96<<20, 256<<20, 128<<20, 256<<20)) do demo, run, memory
    (; demo..., run, memory)
end
