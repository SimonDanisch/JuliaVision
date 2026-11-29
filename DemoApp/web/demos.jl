using ColorTypes: Gray, RGB, red, green, blue
using GeometryBasics: Point2f, Point3f, Rect3f, Sphere, Tesselation, Vec3f, normal_mesh
using FileIO: load
import KernelAbstractions as KA
using Hikari, Mantle, NeuralLUTRunner, DepthAnythingRunner, OIDNRunner, UVDocRunner
using Random: Xoshiro, randn

function sphere!(scene, center, radius, material)
    return push!(scene, normal_mesh(Tesselation(Sphere(Point3f(center...), Float32(radius)), 20)), material)
end

function hikari(c, device)
    scene = Hikari.Scene(; backend=device, hw_accel=false)
    push!(scene, normal_mesh(Rect3f(Vec3f(-12, -12, -0.12), Vec3f(24, 24, 0.12))),
          Hikari.Glossy(; roughness=0.27, color=(0.23, 0.25, 0.28)))
    sphere!(scene, (-0.95, -0.25, 0.72), 0.72, Hikari.Diffuse(; color=(0.78, 0.23, 0.10)))
    sphere!(scene, (0.06, 0.68, 0.82), 0.82, Hikari.Dielectric(; ior=1.45f0, roughness=0.14f0))
    sphere!(scene, (0.92, -0.48, 0.76), 0.76, Hikari.Glossy(; roughness=0.2, color=(0.42, 0.13, 0.74)))
    push!(scene, Hikari.PointLight(Point3f(-3, -2, 5), Hikari.RGBSpectrum(55f0, 43f0, 34f0)))
    push!(scene, Hikari.PointLight(Point3f(1, 3, 3), Hikari.RGBSpectrum(14f0, 34f0, 50f0)))
    push!(scene, Hikari.PointLight(Point3f(2, -4, 3), Hikari.RGBSpectrum(18f0, 19f0, 24f0)))
    Hikari.sync!(scene)

    film = Hikari.Film(device, Hikari.Film(Point2f(256, 192)))
    camera = Hikari.PerspectiveCamera(Point3f(0, -6.2, 2.45), Point3f(0, 0, 0.55), film; fov=36f0)
    integrator = Hikari.VolPath(; samples=20, max_depth=4)
    try
        image = nothing
        samples = 0
        for batch in (1, 9, 10)
            Hikari.render!(integrator, scene, film, camera; samples=batch)
            samples += batch
            pixels = Hikari.postprocess!(film; exposure=1.25f0, wait=false)
            image = frame!(c, pixels; channels=4, samples)
        end
        return image
    finally
        close(integrator)
        Hikari.free!(film)
    end
end

function sample_image(path, height, width)
    image = load(path)
    h, w = size(image)
    rows = range(1, h; length=height)
    cols = range(1, w; length=width)
    return RGB{Float32}.(image[round.(Int, rows), round.(Int, cols)])
end

function neurallut(c, device)
    sample = sample_image(joinpath(@__DIR__, "..", "..", "media", "qwenimage", "fox.jpg"), 160, 256)
    model = NeuralLUTRunner.neurallut(; backend=device)
    image = KA.allocate(device, RGB{Float32}, size(sample))
    output = similar(image)
    input!(c, device, image, sample)
    NeuralLUTRunner.grade!(model, output, image)
    return frame!(c, output; channels=3)
end

function depthanything(c, device)
    sample = sample_image(joinpath(@__DIR__, "..", "..", "media", "qwenimage", "fox.jpg"), 160, 256)
    model = DepthAnythingRunner.depthanything(; backend=device)
    image = KA.allocate(device, RGB{Float32}, size(sample))
    input!(c, device, image, sample)
    depth = DepthAnythingRunner.depthmap!(model, image)
    values = frame!(c, reshape(depth, size(depth, 1), size(depth, 2)); channels=1)
    lo, hi = extrema(values)
    return Gray{Float32}.((values .- lo) ./ max(hi - lo, eps(Float32)))
end

function denoise(c, device)
    sample = sample_image(joinpath(@__DIR__, "..", "..", "media", "qwenimage", "fox.jpg"), 128, 160)
    rng = Xoshiro(42)
    noisy = map(sample) do px
        values = map((red(px), green(px), blue(px))) do channel
            return clamp(channel + (0.02f0 + 0.16f0 * sqrt(channel)) * randn(rng, Float32), 0f0, 1f0)
        end
        return RGB{Float32}(values...)
    end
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
    flat = sample_image(path, 320, 224)
    height, width = size(flat)
    # Curve the printed lines in the sample while keeping the page edges in view.
    paper = [flat[clamp(y - round(Int, 15 * sinpi(x / width)), 1, height), x]
             for x in 1:width, y in 1:height]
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

const DEMOS = (
    (; id="hikari", title="Hikari", detail="Progressive path tracing", run=hikari, image_input=false, memory=96<<20),
    (; id="neurallut", title="Neural LUT", detail="Image-adaptive color grading", run=neurallut, image_input=true, memory=96<<20),
    (; id="depth", title="Depth Anything V2", detail="Depth from a single image", run=depthanything, image_input=true, memory=256<<20),
    (; id="oidn", title="Open Image Denoise", detail="Recover detail from a noisy image", run=denoise, image_input=false, memory=128<<20),
    (; id="uvdoc", title="UVDoc", detail="Flatten a curved document", run=flatten_document, image_input=true, memory=256<<20),
)
