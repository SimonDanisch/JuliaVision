using ElectronCall, Mantle, Bonito

function smoke_sam_mask(url)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args=ext.electron_args())
    try
        win = ElectronCall.Window(app, url; width=430, height=900)
        js = """
            (async () => {
                const card = document.querySelector('[data-manifest="sam2.json"]');
                const stop = card.querySelector('[data-toggle]');
                const canvas = card.querySelector('canvas');
                const status = () => card.querySelector('[role=status]').textContent;
                const waiting = () => img.classList.contains('point-select');
                async function wait(check) {
                    const end = Date.now() + 180000;
                    while (!check()) {
                        if (stop.dataset.running === 'false' || Date.now() >= end) throw new Error(status());
                        await new Promise(resolve => setTimeout(resolve, 50));
                    }
                }
                const img = card.querySelector('img');
                stop.click();
                await wait(waiting);
                const r = img.getBoundingClientRect();
                const x = 0.540, y = 0.529;
                img.dispatchEvent(new MouseEvent('click', {
                    clientX: r.left + r.width*x, clientY: r.top + r.height*y,
                }));
                await wait(() => waiting() && !canvas.hidden);
                const {width, height} = canvas;
                const rgba = canvas.getContext('2d').getImageData(0, 0, width, height).data;
                for (let i = 0; i < width * height; i++) {
                    const alpha = rgba[4*i+3];
                    if (alpha === 0 || alpha === 130) continue;
                    // Exclude the antialiased click marker and event coordinate rounding.
                    if (Math.hypot(i % width - x*width, Math.floor(i/width) - y*height) > 12) {
                        throw new Error('The mask should be thresholded at canvas resolution');
                    }
                }
                const mask = Uint8Array.from({length: width*height}, (_, i) =>
                    rgba[4*i+3] >= 96 && rgba[4*i+3] <= 130);
                const foreground = mask.reduce((sum, pixel) => sum + pixel, 0);
                // Start just beside the white click marker, inside the fox.
                const seed = Math.floor(y*height)*width + Math.floor(x*width) + 9;
                if (!mask[seed]) throw new Error('The default mask missed the fox');
                const component = [seed];
                mask[seed] = 0;
                for (const i of component) {
                    const col = i % width;
                    for (const next of [col > 0 ? i-1 : -1, col+1 < width ? i+1 : -1,
                                        i-width, i+width]) {
                        if (!mask[next]) continue;
                        mask[next] = 0;
                        component.push(next);
                    }
                }
                const proposals = card.querySelector('[data-mask]').options.length;
                const controls = card.querySelector('[data-points]');
                if (!controls.hidden) {
                    const click = (x, y, shiftKey = false) => img.dispatchEvent(new MouseEvent('click', {
                        clientX: r.left + r.width*x, clientY: r.top + r.height*y, shiftKey,
                    }));
                    const first = canvas.toDataURL();
                    click(0.56, 0.69);
                    await wait(() => waiting() && status().startsWith('2 of'));
                    if (canvas.toDataURL() === first) throw new Error('The second point had no effect');
                    click(0.80, 0.60, true);
                    await wait(() => waiting() && status().startsWith('3 of'));
                    click(0.38, 0.62);
                    await wait(() => waiting() && status().startsWith('4 of'));
                    controls.querySelector('[data-undo-point]').click();
                    await wait(() => waiting() && status().startsWith('3 of'));
                    controls.querySelector('[data-clear-points]').click();
                    await wait(() => waiting() && canvas.hidden);
                    click(x, y);
                    await wait(() => waiting() && status().startsWith('1 of'));
                    if (canvas.toDataURL() !== first) throw new Error('Clearing points did not restore the original mask');
                }
                stop.click();
                return [foreground, foreground-component.length, proposals];
            })()
        """
        foreground, detached, proposals = ElectronCall.@js win js
        @assert foreground > 50_000
        @assert detached <= 0.01 * foreground "The default fox mask has $detached detached pixels"
        @assert proposals == 3
        println("SAM fox mask: $foreground foreground pixels, $detached detached, $proposals proposals")
    finally
        close(app)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the served demo URL")
    smoke_sam_mask(only(ARGS))
end
