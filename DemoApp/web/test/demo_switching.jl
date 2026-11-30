using ElectronCall, Mantle, Bonito

function smoke_demo_switching(url)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args=ext.electron_args())
    try
        win = ElectronCall.Window(app, url; width=850, height=800)
        js = raw"""
            (async () => {
                const get = id => {
                    const card = document.querySelector(`[data-manifest="${id}.json"]`);
                    const toggle = card.querySelector('[data-toggle]');
                    return {toggle, status: () => card.querySelector('[role=status]').textContent,
                        canvas: card.querySelector('canvas')};
                };
                const hikari = get('hikari');
                const lut = get('neurallut');
                let devices = 0, compiles = 0, storage = 0;
                const live = new WeakSet();
                const requestDevice = GPUAdapter.prototype.requestDevice;
                const compile = GPUDevice.prototype.createComputePipelineAsync;
                const createBuffer = GPUDevice.prototype.createBuffer;
                const destroy = GPUBuffer.prototype.destroy;
                GPUAdapter.prototype.requestDevice = function (...args) {
                    devices++;
                    return requestDevice.apply(this, args);
                };
                GPUDevice.prototype.createComputePipelineAsync = function (...args) {
                    compiles++;
                    return compile.apply(this, args);
                };
                GPUDevice.prototype.createBuffer = function (descriptor) {
                    const buffer = createBuffer.call(this, descriptor);
                    if (descriptor.usage & GPUBufferUsage.STORAGE) {
                        live.add(buffer);
                        storage += buffer.size;
                    }
                    return buffer;
                };
                GPUBuffer.prototype.destroy = function () {
                    if (live.delete(this)) storage -= this.size;
                    return destroy.call(this);
                };
                async function wait(check, failure) {
                    const deadline = Date.now() + 160000;
                    while (!check()) {
                        if (Date.now() > deadline) throw new Error(failure());
                        await new Promise(resolve => setTimeout(resolve, 50));
                    }
                }
                hikari.toggle.click();
                await wait(() => parseInt(hikari.status()) >= 4, hikari.status);
                lut.toggle.click();
                await wait(() => hikari.status() === 'Paused', hikari.status);
                if (hikari.canvas.hidden || hikari.toggle.textContent !== 'Start') throw new Error('The paused frame disappeared');
                await wait(() => lut.toggle.dataset.running === 'false', lut.status);
                if (lut.status() !== 'Complete' || storage !== 0) throw new Error(`First switch: ${lut.status()} · ${storage} bytes remain`);
                const warm = compiles;
                lut.toggle.click();
                await wait(() => lut.toggle.dataset.running === 'false', lut.status);
                return [devices, compiles - warm, storage, lut.status()];
            })()
        """
        result = ElectronCall.@js win js
        @assert result == [1, 0, 0, "Complete"] result
        println("Hikari paused for Neural LUT, one GPUDevice was reused, and the warm run rebuilt no pipelines")
    finally
        close(app)
    end
end
