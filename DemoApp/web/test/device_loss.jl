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
                const adapter = GPU.prototype.requestAdapter;
                const map = GPUBuffer.prototype.mapAsync;
                const submit = GPUQueue.prototype.submit;
                const compile = GPUDevice.prototype.createComputePipelineAsync;
                const diagnostics = GPUShaderModule.prototype.getCompilationInfo;
                let device;
                let dropDiagnostics = false;
                window.webgpuTest = {attempts: 0, drops: 0, remaining: 1, compileDrops: 0, adapters: 0};
                GPU.prototype.requestAdapter = function (...args) {
                    if (++window.webgpuTest.adapters === 1) return Promise.resolve(null);
                    return adapter.apply(this, args);
                };
                GPUAdapter.prototype.requestDevice = async function (...args) {
                    device = await request.apply(this, args);
                    window.webgpuTest.attempts++;
                    return device;
                };
                GPUBuffer.prototype.mapAsync = function (...args) {
                    if (window.webgpuTest.hangReadback) {
                        window.webgpuTest.hangReadback = false;
                        window.webgpuTest.waitingForGPU = true;
                        return new Promise(() => {});
                    }
                    if (window.webgpuTest.remaining > 0) {
                        window.webgpuTest.remaining--;
                        window.webgpuTest.drops++;
                        device.destroy();
                    }
                    return map.apply(this, args);
                };
                GPUQueue.prototype.submit = function (...args) {
                    if (window.webgpuTest.failSubmit) {
                        window.webgpuTest.failSubmit = false;
                        throw new Error("vkQueueSubmit failed with VK_ERROR_DEVICE_LOST");
                    }
                    return submit.apply(this, args);
                };
                GPUDevice.prototype.createComputePipelineAsync = function (...args) {
                    if (window.webgpuTest.dropCompilation) {
                        window.webgpuTest.dropCompilation = false;
                        dropDiagnostics = true;
                        return Promise.reject(new Error("Compilation interrupted"));
                    }
                    return compile.apply(this, args);
                };
                GPUShaderModule.prototype.getCompilationInfo = function (...args) {
                    if (dropDiagnostics) {
                        dropDiagnostics = false;
                        window.webgpuTest.compileDrops++;
                        return Promise.reject(new Error("Instance dropped error in getCompilationInfo"));
                    }
                    return diagnostics.apply(this, args);
                };
                return true;
            })()
        """)
        card = "document.querySelector('[data-manifest=\\\"neurallut.json\\\"]')"
        status() = evaluate("$card.querySelector('[role=status]').textContent")
        stop_disabled() = evaluate("$card.querySelector('[data-toggle]').dataset.running === 'false'")
        start() = evaluate("$card.querySelector('[data-toggle]').click(); true")
        start()
        @assert timedwait(stop_disabled, 100; pollint=0.1) == :ok status()
        @assert status() == "Complete" status()
        @assert evaluate("[window.webgpuTest.attempts, window.webgpuTest.drops]") == [2, 1]
        @assert evaluate("window.webgpuTest.adapters >= 3")
        @assert evaluate("!$card.querySelector('canvas').hidden")
        println("A real GPUDevice destruction at mapAsync opened one fresh device and produced an image")

        evaluate("window.webgpuTest.remaining = 3; true")
        start()
        @assert timedwait(stop_disabled, 100; pollint=0.1) == :ok status()
        @assert startswith(status(), "WebGPU device lost during") status()
        @assert evaluate("window.webgpuTest.drops") == 3
        @assert evaluate("!$card.querySelector('[data-toggle]').disabled")
        println("Repeated device loss is reported after one retry and leaves Start available")

        attempts = evaluate("window.webgpuTest.attempts")
        evaluate("Object.assign(window.webgpuTest, {remaining: 0, dropCompilation: true}); true")
        start()
        @assert timedwait(stop_disabled, 100; pollint=0.1) == :ok status()
        @assert status() == "Complete" status()
        @assert evaluate("[window.webgpuTest.attempts, window.webgpuTest.compileDrops]") == [attempts + 2, 1]
        println("A dropped compilation instance opened a fresh device and produced an image")

        attempts = evaluate("window.webgpuTest.attempts")
        evaluate("window.webgpuTest.failSubmit = true; true")
        start()
        @assert timedwait(stop_disabled, 100; pollint=0.1) == :ok status()
        @assert status() == "Complete" status()
        @assert evaluate("window.webgpuTest.attempts") == attempts + 1
        println("The Vulkan device-loss error recovered when submission failed before device.lost")

        evaluate("window.webgpuTest.hangReadback = true; true")
        start()
        @assert timedwait(() -> evaluate("!!window.webgpuTest.waitingForGPU"), 30; pollint=0.1) == :ok status()
        start()
        @assert timedwait(stop_disabled, 8; pollint=0.1) == :ok status()
        @assert status() == "Stopped" status()
        start()
        @assert timedwait(stop_disabled, 100; pollint=0.1) == :ok status()
        @assert status() == "Complete" status()
        println("Stop released an unresponsive readback and the next run succeeded")
    finally
        close(app)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the served demo URL")
    smoke_device_loss(only(ARGS))
end
