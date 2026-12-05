enable f16;

@group(0) @binding(0) var<storage, read> args: array<u32>;
HEAP_BINDINGS

fn load(heap: u32, index: u32) -> u32 {
    switch heap {
        HEAP_LOADS
        default: { return 0u; }
    }
}

fn save(heap: u32, index: u32, value: f32) {
    switch heap {
        HEAP_STORES
        default: {}
    }
}

var<workgroup> ta: array<f16,2080>;
const tile_columns = TILE_COLUMNSu;
const column_stride = tile_columns + 1u;
const columns_per_lane = tile_columns / 16u;
var<workgroup> tb: array<f16, 32u * column_stride>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid:u32, @builtin(workgroup_id) group:vec3<u32>,
        @builtin(num_workgroups) grid:vec3<u32>) {
    let m = args[ROWS];
    let n = args[COLUMNS];
    let k = args[WIDTH];
    let tile = GROUP_INDEX;
    let row = (tile % (m / 64u)) * 64u;
    let col = (tile / (m / 64u)) * tile_columns;
    if (col >= n) { return; }
    let mr = (lid % 16u) * 4u;
    let nc = (lid / 16u) * columns_per_lane;
    let ac = args[WEIGHT_OFFSET]/4u;
    let bc = args[INPUT_OFFSET]/4u;
    let ah = args[WEIGHT_HEAP];
    let bh = args[INPUT_HEAP];
    let ch = args[OUT_HEAP];
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);
    // Accumulate 32 products in f16, then add each partial sum in f32.
    for (var base = 0u; base < k; base += 32u) {
        for (var index = lid; index < 32u * tile_columns; index += 256u) {
            let bk = base + index % 32u;
            let bj = col + index / 32u;
            var b = 0.0h;
            if (bj < n) { b = f16(bitcast<f32>(load(bh, bc + bk + bj*k))); }
            tb[index%32u*column_stride + index/32u] = b;
        }
        // A Q4_K block has four header words and 32 words of nibbles.
        let arow = lid % 64u;
        let part = lid / 64u;
        let band = (base % 256u) / 32u;
        let block = ac + ((row + arow) * (k / 256u) + base / 256u)*36u;
        let pair = unpack2x16float(load(ah, block));
        let scword = load(ah, block + 1u);
        let minword = load(ah, block + 2u);
        var scale = (scword >> ((band & 3u)*8u)) & 63u;
        var minimum = (minword >> ((band & 3u)*8u)) & 63u;
        if band >= 4u {
            let lo = load(ah, block + 3u) >> ((band & 3u)*8u);
            scale = (lo & 15u) | ((((scword >> ((band & 3u)*8u)) >> 6u) & 3u) << 4u);
            minimum = ((lo >> 4u) & 15u) | ((((minword >> ((band & 3u)*8u)) >> 6u) & 3u) << 4u);
        }
        let d = pair[0] * f32(scale);
        let dm = pair[1] * f32(minimum);
        let word = block + 4u + (band / 2u)*8u + part*2u;
        let shift = (band & 1u)*4u;
        let lo = load(ah, word) >> shift;
        let hi = load(ah, word + 1u) >> shift;
        for (var i = 0u; i < 4u; i++) {
            let j = part*8u + i;
            ta[j*65u + arow] = f16(d*f32((lo >> (8u*i)) & 15u) - dm);
            ta[(j+4u)*65u + arow] = f16(d*f32((hi >> (8u*i)) & 15u) - dm);
        }
        workgroupBarrier();
        var p0 = vec4<f16>(0.0h);
        var p1 = vec4<f16>(0.0h);
        var p2 = vec4<f16>(0.0h);
        var p3 = vec4<f16>(0.0h);
        for (var inner = 0u; inner < 32u; inner++) {
            let ro = inner*65u + mr;
            let co = inner*column_stride + nc;
            let a = vec4<f16>(ta[ro],ta[ro+1u],ta[ro+2u],ta[ro+3u]);
            p0 = fma(a, vec4<f16>(tb[co+0u]), p0);
            if columns_per_lane == 4u {
                p1 = fma(a, vec4<f16>(tb[co+1u]), p1);
                p2 = fma(a, vec4<f16>(tb[co+2u]), p2);
                p3 = fma(a, vec4<f16>(tb[co+3u]), p3);
            }
        }
        c0 += vec4<f32>(p0);
        c1 += vec4<f32>(p1);
        c2 += vec4<f32>(p2);
        c3 += vec4<f32>(p3);
        workgroupBarrier();
    }
    let cc = args[OUT_OFFSET]/4u + (col+nc)*m + row+mr;
    if (col+nc+0u < n) {
        save(ch, cc + 0u*m + 0u, c0[0u]);
        save(ch, cc + 0u*m + 1u, c0[1u]);
        save(ch, cc + 0u*m + 2u, c0[2u]);
        save(ch, cc + 0u*m + 3u, c0[3u]);
    }
    if (columns_per_lane == 4u && col+nc+1u < n) {
        save(ch, cc + 1u*m + 0u, c1[0u]);
        save(ch, cc + 1u*m + 1u, c1[1u]);
        save(ch, cc + 1u*m + 2u, c1[2u]);
        save(ch, cc + 1u*m + 3u, c1[3u]);
    }
    if (columns_per_lane == 4u && col+nc+2u < n) {
        save(ch, cc + 2u*m + 0u, c2[0u]);
        save(ch, cc + 2u*m + 1u, c2[1u]);
        save(ch, cc + 2u*m + 2u, c2[2u]);
        save(ch, cc + 2u*m + 3u, c2[3u]);
    }
    if (columns_per_lane == 4u && col+nc+3u < n) {
        save(ch, cc + 3u*m + 0u, c3[0u]);
        save(ch, cc + 3u*m + 1u, c3[1u]);
        save(ch, cc + 3u*m + 2u, c3[2u]);
        save(ch, cc + 3u*m + 3u, c3[3u]);
    }
}
