using ElectronCall, Mantle, Bonito

# Exercise the published player on a real WebGPU adapter. Destroy the device
# immediately before a real mapAsync call to force the readback failure.
function smoke_device_loss(url; electron_args=String[])
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args=[ext.electron_args(); electron_args])
    try
        win = ElectronCall.Window(app, url; width=430, height=900)
        evaluate(js) = ElectronCall.@js win js
        @assert evaluate("""
            (() => {
                const request = GPUAdapter.prototype.requestDevice;
                const map = GPUBuffer.prototype.mapAsync;
                let device;
                window.webgpuTest = {attempts: 0, drops: 0, remaining: 1};
                GPUAdapter.prototype.requestDevice = async function (...args) {
                    device = await request.apply(this, args);
                    window.webgpuTest.attempts++;
                    return device;
                };
                GPUBuffer.prototype.mapAsync = function (...args) {
                    if (window.webgpuTest.remaining > 0) {
                        window.webgpuTest.remaining--;
                        window.webgpuTest.drops++;
                        device.destroy();
                    }
                    return map.apply(this, args);
                };
                return true;
            })()
        """)
        card = "document.querySelector('[data-manifest=\\\"neurallut.json\\\"]')"
        status() = evaluate("$card.querySelector('[role=status]').textContent")
        stop_disabled() = evaluate("$card.querySelector('[data-stop]').disabled")
        start() = evaluate("$card.querySelector('[data-start]').click(); true")
        start()
        @assert timedwait(stop_disabled, 100; pollint=0.1) == :ok status()
        @assert status() == "Complete" status()
        @assert evaluate("[window.webgpuTest.attempts, window.webgpuTest.drops]") == [2, 1]
        @assert evaluate("!$card.querySelector('canvas').hidden")
        println("A real GPUDevice destruction at mapAsync opened one fresh device and produced an image")

        evaluate("window.webgpuTest.remaining = 3; true")
        start()
        @assert timedwait(stop_disabled, 100; pollint=0.1) == :ok status()
        @assert startswith(status(), "WebGPU device lost during") status()
        @assert evaluate("window.webgpuTest.drops") == 3
        @assert evaluate("!$card.querySelector('[data-start]').disabled")
        println("Repeated device loss is reported after one retry and leaves Start available")

        evaluate("window.webgpuTest.remaining = 0; true")
        start()
        @assert timedwait(stop_disabled, 100; pollint=0.1) == :ok status()
        @assert status() == "Complete" status()
    finally
        close(app)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the served demo URL")
    smoke_device_loss(only(ARGS))
end
