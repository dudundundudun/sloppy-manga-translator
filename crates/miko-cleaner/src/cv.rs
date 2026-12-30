#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CcComponent {
    pub label: u32,
    pub left: usize,
    pub top: usize,
    pub width: usize,
    pub height: usize,
    pub area: usize,
}

#[derive(Debug, Clone)]
pub struct CcResult {
    pub width: usize,
    pub height: usize,
    pub labels: Vec<u32>,
    pub stats: Vec<CcComponent>,
}

/// Порог Отсу за один линейный проход по 256-бинной гистограмме.
pub fn otsu_threshold(gray: &[u8]) -> u8 {
    if gray.is_empty() {
        return 127;
    }
    let mut hist = [0u64; 256];
    let mut total_sum = 0.0f64;
    for &px in gray {
        hist[px as usize] += 1;
        total_sum += px as f64;
    }
    let total = gray.len() as f64;
    let mut sum_b = 0.0f64;
    let mut w_b = 0.0f64;
    let mut max_var = -1.0f64;
    let mut sum_best_t = 0usize;
    let mut count_best_t = 0usize;

    for (t, &cnt) in hist.iter().enumerate() {
        w_b += cnt as f64;
        if w_b <= 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f <= 0.0 {
            break;
        }
        sum_b += (t as f64) * (cnt as f64);
        let m_b = sum_b / w_b;
        let m_f = (total_sum - sum_b) / w_f;
        let diff = m_b - m_f;
        let var_between = w_b * w_f * diff * diff;
        if var_between > max_var + 1e-6 {
            max_var = var_between;
            sum_best_t = t;
            count_best_t = 1;
        } else if (var_between - max_var).abs() <= 1e-6 {
            sum_best_t += t;
            count_best_t += 1;
        }
    }
    sum_best_t
        .checked_div(count_best_t)
        .map(|v| v as u8)
        .unwrap_or(127)
}

/// 8-связные компоненты связности на Union-Find без OpenCV.
pub fn connected_components(binary: &[u8], width: usize, height: usize) -> CcResult {
    let n = width.saturating_mul(height);
    let mut labels = vec![0u32; n];
    if n == 0 || binary.len() < n {
        return CcResult {
            width,
            height,
            labels,
            stats: Vec::new(),
        };
    }

    let mut parent: Vec<u32> = vec![0];
    let find = |parent: &mut Vec<u32>, mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    };
    let union = |parent: &mut Vec<u32>, a: u32, b: u32| -> u32 {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra == rb {
            ra
        } else if ra < rb {
            parent[rb as usize] = ra;
            ra
        } else {
            parent[ra as usize] = rb;
            rb
        }
    };

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            if binary[row + x] == 0 {
                continue;
            }
            let mut nbrs = [0u32; 4];
            let mut nb_cnt = 0usize;
            if x > 0 && labels[row + x - 1] > 0 {
                nbrs[nb_cnt] = labels[row + x - 1];
                nb_cnt += 1;
            }
            if y > 0 {
                let prev = (y - 1) * width;
                if x > 0 && labels[prev + x - 1] > 0 {
                    nbrs[nb_cnt] = labels[prev + x - 1];
                    nb_cnt += 1;
                }
                if labels[prev + x] > 0 {
                    nbrs[nb_cnt] = labels[prev + x];
                    nb_cnt += 1;
                }
                if x + 1 < width && labels[prev + x + 1] > 0 {
                    nbrs[nb_cnt] = labels[prev + x + 1];
                    nb_cnt += 1;
                }
            }
            if nb_cnt == 0 {
                let next_id = parent.len() as u32;
                parent.push(next_id);
                labels[row + x] = next_id;
            } else {
                let mut min_lbl = nbrs[0];
                for &k in &nbrs[1..nb_cnt] {
                    min_lbl = union(&mut parent, min_lbl, k);
                }
                labels[row + x] = min_lbl;
            }
        }
    }

    let mut remap = vec![0u32; parent.len()];
    let mut final_count = 0u32;
    for (i, rem) in remap.iter_mut().enumerate().take(parent.len()).skip(1) {
        let r = find(&mut parent, i as u32);
        if r == i as u32 {
            final_count += 1;
            *rem = final_count;
        }
    }
    for i in 1..parent.len() {
        let r = find(&mut parent, i as u32);
        remap[i] = remap[r as usize];
    }

    let mut min_x = vec![usize::MAX; final_count as usize];
    let mut min_y = vec![usize::MAX; final_count as usize];
    let mut max_x = vec![0usize; final_count as usize];
    let mut max_y = vec![0usize; final_count as usize];
    let mut area = vec![0usize; final_count as usize];

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let raw_l = labels[row + x];
            if raw_l == 0 {
                continue;
            }
            let fl = remap[raw_l as usize];
            labels[row + x] = fl;
            let idx = (fl - 1) as usize;
            min_x[idx] = min_x[idx].min(x);
            min_y[idx] = min_y[idx].min(y);
            max_x[idx] = max_x[idx].max(x);
            max_y[idx] = max_y[idx].max(y);
            area[idx] += 1;
        }
    }

    let stats = (0..final_count as usize)
        .map(|i| CcComponent {
            label: (i + 1) as u32,
            left: min_x[i],
            top: min_y[i],
            width: max_x[i] - min_x[i] + 1,
            height: max_y[i] - min_y[i] + 1,
            area: area[i],
        })
        .collect();

    CcResult {
        width,
        height,
        labels,
        stats,
    }
}

/// Точное 1D преобразование квадрата расстояния Фельзеншвальба–Хаттенлохера за O(N).
fn dt_1d(f: &[f32], d: &mut [f32], v: &mut [isize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k: usize = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let qf = q as f32;
        let fq = f[q];
        loop {
            let vk = v[k] as usize;
            let vk_f = vk as f32;
            let denom = 2.0 * (qf - vk_f);
            let s = ((fq + qf * qf) - (f[vk] + vk_f * vk_f)) / denom;
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                k += 1;
                v[k] = q as isize;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut k_scan: usize = 0;
    for (q, dq) in d.iter_mut().enumerate().take(n) {
        let qf = q as f32;
        while z[k_scan + 1] < qf {
            k_scan += 1;
        }
        let vk = v[k_scan] as usize;
        let dx = qf - (vk as f32);
        *dq = dx * dx + f[vk];
    }
}

/// Точный линейный O(N) L2 Distance Transform (расстояние до ближайшего нулевого пикселя фона).
pub fn distance_transform_l2(binary: &[u8], width: usize, height: usize) -> Vec<f32> {
    let n = width.saturating_mul(height);
    if n == 0 || binary.len() < n {
        return vec![0.0; n];
    }
    let inf = 1.0e12f32;
    let mut grid: Vec<f32> = binary[..n]
        .iter()
        .map(|&px| if px == 0 { 0.0 } else { inf })
        .collect();

    let max_dim = width.max(height);
    let mut f_buf = vec![0.0f32; max_dim];
    let mut d_buf = vec![0.0f32; max_dim];
    let mut v_buf = vec![0isize; max_dim];
    let mut z_buf = vec![0.0f32; max_dim + 1];

    // Проход по столбцам
    for x in 0..width {
        for y in 0..height {
            f_buf[y] = grid[y * width + x];
        }
        dt_1d(
            &f_buf[..height],
            &mut d_buf[..height],
            &mut v_buf,
            &mut z_buf,
        );
        for y in 0..height {
            grid[y * width + x] = d_buf[y];
        }
    }

    // Проход по строкам + sqrt
    for y in 0..height {
        let row = y * width;
        f_buf[..width].copy_from_slice(&grid[row..row + width]);
        dt_1d(&f_buf[..width], &mut d_buf[..width], &mut v_buf, &mut z_buf);
        for x in 0..width {
            grid[row + x] = d_buf[x].sqrt();
        }
    }

    grid
}

/// Кубический сплайн Эрмита H(u) для замыкания разорванной стенки баббла по концевым касательным.
pub fn hermite_wall_bridge(
    p_a: [f32; 2],
    t_a: [f32; 2],
    p_b: [f32; 2],
    t_b: [f32; 2],
    num_pts: usize,
) -> Vec<[i32; 2]> {
    let steps = num_pts.max(4);
    let dx = p_b[0] - p_a[0];
    let dy = p_b[1] - p_a[1];
    let chord = (dx * dx + dy * dy).sqrt();
    let mut out = Vec::with_capacity(steps);
    for i in 0..steps {
        let u = (i as f32) / ((steps - 1) as f32);
        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let x = h00 * p_a[0] + h10 * (chord * t_a[0]) + h01 * p_b[0] + h11 * (chord * t_b[0]);
        let y = h00 * p_a[1] + h10 * (chord * t_a[1]) + h01 * p_b[1] + h11 * (chord * t_b[1]);
        out.push([x.round() as i32, y.round() as i32]);
    }
    out
}

/// Растеризует произвольный полигон в бинарную маску (`0`/`255`) методом scanline even-odd.
pub fn fill_polygon(poly: &[[i32; 2]], width: usize, height: usize) -> Vec<u8> {
    let n = width.saturating_mul(height);
    let mut mask = vec![0u8; n];
    if n == 0 || poly.len() < 3 {
        return mask;
    }

    let mut min_y = i32::MAX;
    let mut max_y = i32::MIN;
    for &[_, y] in poly {
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let y0 = min_y.clamp(0, height as i32) as usize;
    let y1 = max_y.saturating_add(1).clamp(0, height as i32) as usize;
    if y0 >= y1 {
        return mask;
    }

    let mut xs = Vec::with_capacity(poly.len());
    let m = poly.len();
    for y in y0..y1 {
        xs.clear();
        let yf = y as f32 + 0.5;
        for i in 0..m {
            let [x_a, y_a] = poly[i];
            let [x_b, y_b] = poly[(i + 1) % m];
            let ya = y_a as f32;
            let yb = y_b as f32;
            if (ya <= yf && yb > yf) || (yb <= yf && ya > yf) {
                let t = (yf - ya) / (yb - ya);
                let xi = x_a as f32 + t * ((x_b - x_a) as f32);
                xs.push(xi);
            }
        }
        xs.sort_by(f32::total_cmp);
        for pair in xs.as_chunks::<2>().0 {
            let sx = (pair[0].ceil() as i32).clamp(0, width as i32) as usize;
            let ex = (pair[1].floor() as i32)
                .saturating_add(1)
                .clamp(0, width as i32) as usize;
            if sx < ex {
                let row = y * width;
                for x in sx..ex {
                    mask[row + x] = 255;
                }
            }
        }
    }
    mask
}

/// Рисует заполненный круг радиуса `radius` в одноканальной маске.
pub fn draw_circle(mask: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, radius: i32, val: u8) {
    let n = w.saturating_mul(h);
    if w == 0 || h == 0 || mask.len() < n {
        return;
    }
    if radius <= 0 {
        if cx >= 0 && cy >= 0 && (cx as usize) < w && (cy as usize) < h {
            mask[(cy as usize) * w + (cx as usize)] = val;
        }
        return;
    }
    let cx64 = cx as i64;
    let cy64 = cy as i64;
    let r64 = radius as i64;
    let w64 = w as i64;
    let h64 = h as i64;
    if cx64 + r64 < 0 || cx64 - r64 >= w64 || cy64 + r64 < 0 || cy64 - r64 >= h64 {
        return;
    }

    let r2 = r64 * r64;
    let y0 = (cy64 - r64).clamp(0, h64) as usize;
    let y1 = (cy64 + r64 + 1).clamp(0, h64) as usize;
    let x0 = (cx64 - r64).clamp(0, w64) as usize;
    let x1 = (cx64 + r64 + 1).clamp(0, w64) as usize;
    for y in y0..y1 {
        let dy = y as i64 - cy64;
        let dy2 = dy * dy;
        let row = y * w;
        for x in x0..x1 {
            let dx = x as i64 - cx64;
            if dx * dx + dy2 <= r2 {
                mask[row + x] = val;
            }
        }
    }
}

/// Рисует ломаную линию толщиной `radius` (через круговую кисть).
pub fn draw_polyline(mask: &mut [u8], w: usize, h: usize, pts: &[[i32; 2]], radius: i32, val: u8) {
    if pts.is_empty() {
        return;
    }
    if pts.len() == 1 {
        draw_circle(mask, w, h, pts[0][0], pts[0][1], radius, val);
        return;
    }
    let max_steps = (w.max(h) as i64 * 4).max(64);
    for seg in pts.windows(2) {
        let [x0, y0] = seg[0];
        let [x1, y1] = seg[1];
        let steps = (x1 as i64 - x0 as i64)
            .abs()
            .max((y1 as i64 - y0 as i64).abs())
            .clamp(1, max_steps) as usize;
        for s in 0..=steps {
            let t = (s as f32) / (steps as f32);
            let px = (x0 as f32 + t * ((x1 as f32) - (x0 as f32))).round() as i32;
            let py = (y0 as f32 + t * ((y1 as f32) - (y0 as f32))).round() as i32;
            draw_circle(mask, w, h, px, py, radius, val);
        }
    }
}

/// Точная евклидова дилатация круглым ядром радиуса `radius` за O(N) через L2 Distance Transform.
pub fn dilate_ellipse(mask: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let n = w.saturating_mul(h);
    if n == 0 || mask.len() < n {
        return vec![0u8; n];
    }
    if radius == 0 {
        return mask[..n]
            .iter()
            .map(|&p| if p > 0 { 255 } else { 0 })
            .collect();
    }
    if !mask[..n].iter().any(|&p| p > 0) {
        return vec![0u8; n];
    }
    let inv: Vec<u8> = mask[..n]
        .iter()
        .map(|&p| if p > 0 { 0 } else { 255 })
        .collect();
    let dt = distance_transform_l2(&inv, w, h);
    let r = radius as f32 + 1e-3;
    dt.into_iter()
        .map(|d| if d <= r { 255 } else { 0 })
        .collect()
}

/// Точная евклидова эрозия круглым ядром радиуса `radius` за O(N) через L2 Distance Transform.
pub fn erode_ellipse(mask: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let n = w.saturating_mul(h);
    if n == 0 || mask.len() < n {
        return vec![0u8; n];
    }
    if radius == 0 {
        return mask[..n]
            .iter()
            .map(|&p| if p > 0 { 255 } else { 0 })
            .collect();
    }
    if !mask[..n].contains(&0) {
        return vec![255u8; n];
    }
    let dt = distance_transform_l2(&mask[..n], w, h);
    let r = radius as f32 + 1e-3;
    dt.into_iter()
        .map(|d| if d >= r { 255 } else { 0 })
        .collect()
}

/// Вычисляет поканальную медиану RGB и среднее стандартное отклонение по пикселям `selector > 0`.
pub fn compute_rgb_median_and_std(rgb: &[u8], selector: &[u8]) -> Option<([u8; 3], f32)> {
    let n = selector.len();
    if n == 0 || rgb.len() < n * 3 {
        return None;
    }
    let mut hr = [0u64; 256];
    let mut hg = [0u64; 256];
    let mut hb = [0u64; 256];
    let mut count = 0u64;
    let mut sum = [0.0f64; 3];
    let mut sum_sq = [0.0f64; 3];

    for (i, &sel) in selector.iter().enumerate() {
        if sel == 0 {
            continue;
        }
        let r = rgb[i * 3];
        let g = rgb[i * 3 + 1];
        let b = rgb[i * 3 + 2];
        hr[r as usize] += 1;
        hg[g as usize] += 1;
        hb[b as usize] += 1;
        sum[0] += r as f64;
        sum[1] += g as f64;
        sum[2] += b as f64;
        sum_sq[0] += (r as f64) * (r as f64);
        sum_sq[1] += (g as f64) * (g as f64);
        sum_sq[2] += (b as f64) * (b as f64);
        count += 1;
    }
    if count == 0 {
        return None;
    }

    let hist_median = |hist: &[u64; 256]| -> u8 {
        let target = count.div_ceil(2);
        let mut acc = 0u64;
        for (val, &c) in hist.iter().enumerate() {
            acc += c;
            if acc >= target {
                return val as u8;
            }
        }
        255
    };

    let cf = count as f64;
    let std_c = (0..3)
        .map(|c| {
            let mean = sum[c] / cf;
            (sum_sq[c] / cf - mean * mean).max(0.0).sqrt()
        })
        .sum::<f64>()
        / 3.0;

    Some((
        [hist_median(&hr), hist_median(&hg), hist_median(&hb)],
        std_c as f32,
    ))
}

/// Гармонический солвер Лапласа (Red-Black Gauss-Seidel SOR) для бесшовного инпейнтинга бабблов и градиентов.
pub fn inpaint_laplace_sor(
    rgb: &mut [u8],
    mask: &[u8],
    w: usize,
    h: usize,
    max_iters: usize,
    omega: f32,
) {
    let n = w.saturating_mul(h);
    if n == 0 || rgb.len() < n * 3 || mask.len() < n {
        return;
    }

    let mut red_pts: Vec<(usize, usize)> = Vec::new();
    let mut black_pts: Vec<(usize, usize)> = Vec::new();
    let mut bound_sum = [0.0f64; 3];
    let mut bound_cnt = 0u64;
    let mut global_sum = [0.0f64; 3];
    let mut global_cnt = 0u64;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if mask[idx] > 0 {
                if (x + y) % 2 == 0 {
                    red_pts.push((x, y));
                } else {
                    black_pts.push((x, y));
                }
            } else {
                let r = rgb[idx * 3] as f64;
                let g = rgb[idx * 3 + 1] as f64;
                let b = rgb[idx * 3 + 2] as f64;
                global_sum[0] += r;
                global_sum[1] += g;
                global_sum[2] += b;
                global_cnt += 1;

                let touches_mask = (x > 0 && mask[idx - 1] > 0)
                    || (x + 1 < w && mask[idx + 1] > 0)
                    || (y > 0 && mask[idx - w] > 0)
                    || (y + 1 < h && mask[idx + w] > 0);
                if touches_mask {
                    bound_sum[0] += r;
                    bound_sum[1] += g;
                    bound_sum[2] += b;
                    bound_cnt += 1;
                }
            }
        }
    }

    if red_pts.is_empty() && black_pts.is_empty() {
        return;
    }

    let init_rgb = if bound_cnt > 0 {
        [
            (bound_sum[0] / bound_cnt as f64) as f32,
            (bound_sum[1] / bound_cnt as f64) as f32,
            (bound_sum[2] / bound_cnt as f64) as f32,
        ]
    } else if global_cnt > 0 {
        [
            (global_sum[0] / global_cnt as f64) as f32,
            (global_sum[1] / global_cnt as f64) as f32,
            (global_sum[2] / global_cnt as f64) as f32,
        ]
    } else {
        [255.0f32, 255.0, 255.0]
    };

    let mut fr = vec![0.0f32; n];
    let mut fg = vec![0.0f32; n];
    let mut fb = vec![0.0f32; n];
    for i in 0..n {
        if mask[i] > 0 {
            fr[i] = init_rgb[0];
            fg[i] = init_rgb[1];
            fb[i] = init_rgb[2];
        } else {
            fr[i] = rgb[i * 3] as f32;
            fg[i] = rgb[i * 3 + 1] as f32;
            fb[i] = rgb[i * 3 + 2] as f32;
        }
    }

    let w_sor = omega.clamp(1.0, 1.92);
    let iters = max_iters.max(1);

    let step_color =
        |pts: &[(usize, usize)], fr: &mut [f32], fg: &mut [f32], fb: &mut [f32]| -> f32 {
            let mut max_delta = 0.0f32;
            for &(x, y) in pts {
                let idx = y * w + x;
                let l = if x > 0 { idx - 1 } else { idx };
                let r = if x + 1 < w { idx + 1 } else { idx };
                let u = if y > 0 { idx - w } else { idx };
                let d = if y + 1 < h { idx + w } else { idx };

                let avg_r = 0.25 * (fr[l] + fr[r] + fr[u] + fr[d]);
                let avg_g = 0.25 * (fg[l] + fg[r] + fg[u] + fg[d]);
                let avg_b = 0.25 * (fb[l] + fb[r] + fb[u] + fb[d]);

                let dr = w_sor * (avg_r - fr[idx]);
                let dg = w_sor * (avg_g - fg[idx]);
                let db = w_sor * (avg_b - fb[idx]);

                fr[idx] = (fr[idx] + dr).clamp(0.0, 255.0);
                fg[idx] = (fg[idx] + dg).clamp(0.0, 255.0);
                fb[idx] = (fb[idx] + db).clamp(0.0, 255.0);

                max_delta = max_delta.max(dr.abs()).max(dg.abs()).max(db.abs());
            }
            max_delta
        };

    for _ in 0..iters {
        let d_red = step_color(&red_pts, &mut fr, &mut fg, &mut fb);
        let d_blk = step_color(&black_pts, &mut fr, &mut fg, &mut fb);
        if d_red.max(d_blk) < 0.25 {
            break;
        }
    }

    for &(x, y) in red_pts.iter().chain(black_pts.iter()) {
        let idx = y * w + x;
        rgb[idx * 3] = fr[idx].round().clamp(0.0, 255.0) as u8;
        rgb[idx * 3 + 1] = fg[idx].round().clamp(0.0, 255.0) as u8;
        rgb[idx * 3 + 2] = fb[idx].round().clamp(0.0, 255.0) as u8;
    }
}

/// Результат растеризации видимой разрешённой маски `A` в координатах оригинальной страницы.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedrawMaskRaster {
    /// Плотный прямоугольник `[x0, y0, x1, y1]` ненулевой маски `A` в координатах страницы.
    pub visible_rect: [i32; 4],
    /// Бинарная маска `A` (`0`/`255`) размера `(vw * vh)`.
    pub mask_a: Vec<u8>,
    /// Маска защищённых отверстий и явно стёртых ластиком областей (`0`/`255`) размера `(vw * vh)`.
    pub hole_protect: Vec<u8>,
    /// Число пикселей внутри `A` (`mask_a > 0`).
    pub nonzero_a: usize,
    /// Есть ли защищённые внутренние отверстия внутри `visible_rect`.
    pub has_holes: bool,
}

/// Находит внутренние отверстия (нулевые области, не связанные с внешней границей прямоугольника).
pub fn detect_interior_holes(mask: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w.saturating_mul(h);
    if n == 0 || mask.len() < n {
        return vec![0u8; n];
    }
    let mut visited = vec![false; n];
    let mut queue = std::collections::VecDeque::new();
    for x in 0..w {
        for &y in &[0usize, h.saturating_sub(1)] {
            let idx = y * w + x;
            if mask[idx] == 0 && !visited[idx] {
                visited[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for &x in &[0usize, w.saturating_sub(1)] {
            let idx = y * w + x;
            if mask[idx] == 0 && !visited[idx] {
                visited[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        let nbrs = [
            (x.wrapping_sub(1), y, x > 0),
            (x + 1, y, x + 1 < w),
            (x, y.wrapping_sub(1), y > 0),
            (x, y + 1, y + 1 < h),
        ];
        for (nx, ny, ok) in nbrs {
            if !ok {
                continue;
            }
            let ni = ny * w + nx;
            if !visited[ni] && mask[ni] == 0 {
                visited[ni] = true;
                queue.push_back((nx, ny));
            }
        }
    }
    let mut holes = vec![0u8; n];
    for i in 0..n {
        if mask[i] == 0 && !visited[i] {
            holes[i] = 255;
        }
    }
    holes
}

/// Растеризует упорядоченные мазки (`"brush"` / `"erase"`) в точную видимую маску `A`
/// с защитой стёртых отверстий при расширении `expand_px` и опциональным отсечением по `clip_rect`.
/// Возвращает `None`, если результирующая маска `A` пуста (например, полностью стёрта ластиком).
pub fn rasterize_redraw_mask_a(
    page_w: usize,
    page_h: usize,
    strokes: &[(&str, i32, &[[i32; 2]])],
    expand_px: usize,
    clip_rect: Option<[i32; 4]>,
) -> Option<RedrawMaskRaster> {
    if page_w == 0 || page_h == 0 || strokes.is_empty() {
        return None;
    }
    let exp = expand_px.min(32);
    let pw = page_w as i32;
    let ph = page_h as i32;

    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    let mut has_brush = false;
    for &(tool, radius, pts) in strokes {
        if !tool.eq_ignore_ascii_case("brush") || pts.is_empty() {
            continue;
        }
        has_brush = true;
        let r = radius.clamp(1, 120) + exp as i32 + 1;
        for &[px, py] in pts {
            min_x = min_x.min(px.saturating_sub(r));
            min_y = min_y.min(py.saturating_sub(r));
            max_x = max_x.max(px.saturating_add(r).saturating_add(1));
            max_y = max_y.max(py.saturating_add(r).saturating_add(1));
        }
    }
    if !has_brush {
        return None;
    }

    let mut bx0 = min_x.clamp(0, pw);
    let mut by0 = min_y.clamp(0, ph);
    let mut bx1 = max_x.clamp(bx0, pw);
    let mut by1 = max_y.clamp(by0, ph);
    if let Some(cr) = clip_rect {
        let cx0 = cr[0].clamp(0, pw);
        let cy0 = cr[1].clamp(0, ph);
        let cx1 = cr[2].clamp(cx0, pw);
        let cy1 = cr[3].clamp(cy0, ph);
        bx0 = bx0.max(cx0);
        by0 = by0.max(cy0);
        bx1 = bx1.min(cx1);
        by1 = by1.min(cy1);
    }
    if bx1 <= bx0 || by1 <= by0 {
        return None;
    }

    let bw = (bx1 - bx0) as usize;
    let bh = (by1 - by0) as usize;
    let n = bw.checked_mul(bh)?;
    let mut raw = vec![0u8; n];
    let mut erased = vec![0u8; n];
    let mut local_pts = Vec::new();

    for &(tool, radius, pts) in strokes {
        if pts.is_empty() {
            continue;
        }
        let r = radius.clamp(1, 120);
        local_pts.clear();
        local_pts.reserve(pts.len());
        for &[px, py] in pts {
            local_pts.push([px.saturating_sub(bx0), py.saturating_sub(by0)]);
        }
        if tool.eq_ignore_ascii_case("erase") {
            draw_polyline(&mut raw, bw, bh, &local_pts, r, 0);
            draw_polyline(&mut erased, bw, bh, &local_pts, r, 255);
        } else if tool.eq_ignore_ascii_case("brush") {
            draw_polyline(&mut raw, bw, bh, &local_pts, r, 255);
            draw_polyline(&mut erased, bw, bh, &local_pts, r, 0);
        }
    }

    let mut mask_buf = if exp > 0 {
        let mut expanded = dilate_ellipse(&raw, bw, bh, exp);
        for i in 0..n {
            if erased[i] > 0 {
                expanded[i] = 0;
            }
        }
        expanded
    } else {
        raw
    };

    finalize_tight_mask_a(bx0, by0, bw, bh, &mut mask_buf, Some(&erased))
}

/// Нормализует готовую растровую маску `A` (например, из эталона `grid/mask.png`)
/// в плотный `RedrawMaskRaster` с защитой внутренних отверстий при расширении `expand_px`.
pub fn rasterize_explicit_mask_a(
    page_w: usize,
    page_h: usize,
    rect: [i32; 4],
    mask_bytes: &[u8],
    expand_px: usize,
) -> Option<RedrawMaskRaster> {
    if page_w == 0 || page_h == 0 {
        return None;
    }
    let pw = page_w as i32;
    let ph = page_h as i32;
    let rx0 = rect[0];
    let ry0 = rect[1];
    let rx1 = rect[2];
    let ry1 = rect[3];
    if rx0 < 0 || ry0 < 0 || rx1 <= rx0 || ry1 <= ry0 || rx1 > pw || ry1 > ph {
        return None;
    }
    let rw = (rx1 - rx0) as usize;
    let rh = (ry1 - ry0) as usize;
    let rn = rw.checked_mul(rh)?;
    if mask_bytes.len() != rn {
        return None;
    }

    let bin: Vec<u8> = mask_bytes
        .iter()
        .map(|&v| if v > 0 { 255 } else { 0 })
        .collect();
    let orig_holes = detect_interior_holes(&bin, rw, rh);
    let exp = expand_px.min(32);

    if exp == 0 {
        let mut mask_buf = bin;
        return finalize_tight_mask_a(rx0, ry0, rw, rh, &mut mask_buf, Some(&orig_holes));
    }

    let bx0 = rx0.saturating_sub(exp as i32).clamp(0, pw);
    let by0 = ry0.saturating_sub(exp as i32).clamp(0, ph);
    let bx1 = rx1.saturating_add(exp as i32).clamp(bx0, pw);
    let by1 = ry1.saturating_add(exp as i32).clamp(by0, ph);
    let bw = (bx1 - bx0) as usize;
    let bh = (by1 - by0) as usize;
    let bn = bw.checked_mul(bh)?;
    let mut padded = vec![0u8; bn];
    let mut protect = vec![0u8; bn];
    let ox = (rx0 - bx0) as usize;
    let oy = (ry0 - by0) as usize;
    for y in 0..rh {
        let dst_row = (oy + y) * bw + ox;
        let src_row = y * rw;
        padded[dst_row..dst_row + rw].copy_from_slice(&bin[src_row..src_row + rw]);
        protect[dst_row..dst_row + rw].copy_from_slice(&orig_holes[src_row..src_row + rw]);
    }
    let mut expanded = dilate_ellipse(&padded, bw, bh, exp);
    for i in 0..bn {
        if protect[i] > 0 {
            expanded[i] = 0;
        }
    }
    finalize_tight_mask_a(bx0, by0, bw, bh, &mut expanded, Some(&protect))
}

fn finalize_tight_mask_a(
    bx0: i32,
    by0: i32,
    bw: usize,
    bh: usize,
    mask_buf: &mut [u8],
    erased_or_holes: Option<&[u8]>,
) -> Option<RedrawMaskRaster> {
    let mut min_x = bw;
    let mut min_y = bh;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut nonzero = 0usize;
    for y in 0..bh {
        let row = y * bw;
        for x in 0..bw {
            if mask_buf[row + x] > 0 {
                mask_buf[row + x] = 255;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
                nonzero += 1;
            }
        }
    }
    if nonzero == 0 || max_x <= min_x || max_y <= min_y {
        return None;
    }

    let vw = max_x - min_x;
    let vh = max_y - min_y;
    let mut tight_a = vec![0u8; vw * vh];
    let mut tight_erased = vec![0u8; vw * vh];
    for y in 0..vh {
        let src_row = (min_y + y) * bw + min_x;
        let dst_row = y * vw;
        tight_a[dst_row..dst_row + vw].copy_from_slice(&mask_buf[src_row..src_row + vw]);
        if let Some(er) = erased_or_holes {
            tight_erased[dst_row..dst_row + vw].copy_from_slice(&er[src_row..src_row + vw]);
        }
    }
    let interior_holes = detect_interior_holes(&tight_a, vw, vh);
    let mut has_holes = false;
    let mut hole_protect = vec![0u8; vw * vh];
    for i in 0..(vw * vh) {
        if interior_holes[i] > 0 {
            has_holes = true;
            hole_protect[i] = 255;
        } else if tight_erased[i] > 0 && tight_a[i] == 0 {
            hole_protect[i] = 255;
        }
    }

    Some(RedrawMaskRaster {
        visible_rect: [
            bx0 + min_x as i32,
            by0 + min_y as i32,
            bx0 + max_x as i32,
            by0 + max_y as i32,
        ],
        mask_a: tight_a,
        hole_protect,
        nonzero_a: nonzero,
        has_holes,
    })
}

/// Смешивает вычисленный кандидат `candidate_crop` с основой `base_crop` строго внутри
/// видимой разрешённой маски `A` на независимом буфере.
///
/// Гарантии:
/// - Пиксели с `mask_a[i] == 0` (вне `A` и во всех отверстиях) побайтово копируются из `base_crop`.
/// - Внутреннее сглаживание `feather_px` действует только внутрь `A` от реальных внутренних границ
///   и отверстий, но не ослабляет пиксели на краях самой страницы (4 угла).
/// - Возвращает `(patch_rgb, changed_outside_a)`, где `changed_outside_a` всегда равен `0`.
pub fn blend_candidate_strict_a(
    base_crop: &[u8],
    candidate_crop: &[u8],
    mask_a: &[u8],
    visible_rect: [i32; 4],
    page_w: usize,
    page_h: usize,
    feather_px: u8,
) -> (Vec<u8>, usize) {
    let vw = (visible_rect[2] - visible_rect[0]).max(0) as usize;
    let vh = (visible_rect[3] - visible_rect[1]).max(0) as usize;
    let n = vw.saturating_mul(vh);
    let mut out = base_crop.to_vec();
    if n == 0 || base_crop.len() < n * 3 || candidate_crop.len() < n * 3 || mask_a.len() < n {
        return (out, 0);
    }

    let feather = feather_px.min(12);
    let mut dt_inner: Option<Vec<f32>> = None;
    let mut eff_feather = 0u8;
    if feather > 0 {
        // Встраиваем mask_a в рамку (vw + 2) × (vh + 2):
        // - сторона внутри страницы получает 0 (реальная граница с нетронутым фоном);
        // - сторона, лежащая вплотную к краю страницы, повторяет край mask_a (защита углов/краёв).
        let pw2 = vw + 2;
        let ph2 = vh + 2;
        let mut padded = vec![0u8; pw2 * ph2];
        for y in 0..vh {
            let dst = (y + 1) * pw2 + 1;
            let src = y * vw;
            padded[dst..dst + vw].copy_from_slice(&mask_a[src..src + vw]);
        }
        let touch_left = visible_rect[0] <= 0;
        let touch_top = visible_rect[1] <= 0;
        let touch_right = visible_rect[2] >= page_w as i32;
        let touch_bottom = visible_rect[3] >= page_h as i32;
        if touch_top {
            padded[1..(vw + 1)].copy_from_slice(&mask_a[..vw]);
        }
        if touch_bottom {
            let src_row = (vh - 1) * vw;
            let dst_row = (vh + 1) * pw2 + 1;
            padded[dst_row..(vw + dst_row)].copy_from_slice(&mask_a[src_row..(vw + src_row)]);
        }
        if touch_left {
            for y in 0..vh {
                padded[(y + 1) * pw2] = mask_a[y * vw];
            }
        }
        if touch_right {
            for y in 0..vh {
                padded[(y + 1) * pw2 + vw + 1] = mask_a[y * vw + (vw - 1)];
            }
        }
        if touch_left && touch_top {
            padded[0] = mask_a[0];
        }
        if touch_right && touch_top {
            padded[vw + 1] = mask_a[vw - 1];
        }
        if touch_left && touch_bottom {
            padded[(vh + 1) * pw2] = mask_a[(vh - 1) * vw];
        }
        if touch_right && touch_bottom {
            padded[(vh + 1) * pw2 + vw + 1] = mask_a[(vh - 1) * vw + (vw - 1)];
        }

        if padded.contains(&0) {
            let dt = distance_transform_l2(&padded, pw2, ph2);
            let mut max_dt = 0.0f32;
            let mut inner = vec![0.0f32; n];
            for y in 0..vh {
                for x in 0..vw {
                    let i = y * vw + x;
                    if mask_a[i] > 0 {
                        let d = dt[(y + 1) * pw2 + (x + 1)];
                        inner[i] = d;
                        if d > max_dt {
                            max_dt = d;
                        }
                    }
                }
            }
            // На тонких штрихах (толщиной 1–2 px) не размываем их обратно в оригинал
            let capped = (max_dt.floor() as u32).saturating_sub(1).min(255) as u8;
            eff_feather = feather.min(capped);
            if eff_feather > 0 {
                dt_inner = Some(inner);
            }
        }
    }

    for i in 0..n {
        if mask_a[i] == 0 {
            continue;
        }
        let alpha = if let Some(ref dt) = dt_inner {
            (dt[i] / (eff_feather as f32 + 0.5)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let o = i * 3;
        if alpha >= 0.999 {
            out[o] = candidate_crop[o];
            out[o + 1] = candidate_crop[o + 1];
            out[o + 2] = candidate_crop[o + 2];
        } else {
            let inv = 1.0 - alpha;
            for c in 0..3 {
                let v = base_crop[o + c] as f32 * inv + candidate_crop[o + c] as f32 * alpha;
                out[o + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let mut changed_outside_a = 0usize;
    for (i, &m) in mask_a.iter().enumerate().take(n) {
        if m == 0 {
            let o = i * 3;
            for c in 0..3 {
                if out[o + c] != base_crop[o + c] {
                    out[o + c] = base_crop[o + c];
                    changed_outside_a += 1;
                }
            }
        }
    }

    (out, changed_outside_a)
}

// ---------------------------------------------------------------------------
// MA-12.1: Visual candidate detection (censor bars, mosaic, scan defects,
// large free SFX fallback) with long-strip overlapping windows and strict
// negative filtering against panel frames, grids, hatching, and screentone.
// ---------------------------------------------------------------------------

#[inline]
fn cv_rgb_lum(r: u8, g: u8, b: u8) -> u8 {
    (((77u32 * r as u32) + (150u32 * g as u32) + (29u32 * b as u32)) >> 8) as u8
}

fn rect_u32_iou(a: [u32; 4], b: [u32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = ((ix1 - ix0) as f64) * ((iy1 - iy0) as f64);
    let aa = ((a[2].saturating_sub(a[0])) as f64) * ((a[3].saturating_sub(a[1])) as f64);
    let ba = ((b[2].saturating_sub(b[0])) as f64) * ((b[3].saturating_sub(b[1])) as f64);
    let denom = (aa + ba - inter).max(1.0);
    (inter / denom) as f32
}

fn rect_overlaps_dialogue_block(rect: [u32; 4], blocks: &[miko_core::TextBlock]) -> bool {
    for blk in blocks {
        if blk.is_deleted {
            continue;
        }
        let b = [
            blk.bbox[0].max(0) as u32,
            blk.bbox[1].max(0) as u32,
            blk.bbox[2].max(0) as u32,
            blk.bbox[3].max(0) as u32,
        ];
        if rect_u32_iou(rect, b) >= 0.35 {
            return true;
        }
        // Also skip if fully contained inside a confirmed non-free speech bubble
        if !blk.is_free_text
            && rect[0] >= b[0]
            && rect[1] >= b[1]
            && rect[2] <= b[2]
            && rect[3] <= b[3]
        {
            return true;
        }
    }
    false
}

/// Estimates coarse local art class (`flat`, `hatching`, `screentone`, `lineart`, `mixed`)
/// on the outer ring around `rect`.
pub fn estimate_rect_art_class_hint(img: &image::RgbImage, rect: [u32; 4]) -> String {
    let (pw, ph) = img.dimensions();
    if pw < 8 || ph < 8 || rect[2] <= rect[0] || rect[3] <= rect[1] {
        return "mixed".to_string();
    }
    let pad = 12u32;
    let x0 = rect[0].saturating_sub(pad);
    let y0 = rect[1].saturating_sub(pad);
    let x1 = (rect[2] + pad).min(pw);
    let y1 = (rect[3] + pad).min(ph);

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    let mut gx_sum = 0.0f64;
    let mut gy_sum = 0.0f64;
    let mut diag_sum = 0.0f64;
    let mut high_freq_transitions = 0usize;
    let mut dark_px = 0usize;

    for y in y0..y1 {
        for x in x0..x1 {
            if x >= rect[0] && x < rect[2] && y >= rect[1] && y < rect[3] {
                continue;
            }
            let p = img.get_pixel(x, y);
            let l = cv_rgb_lum(p[0], p[1], p[2]) as f64;
            sum += l;
            sum_sq += l * l;
            count += 1;
            if l < 85.0 {
                dark_px += 1;
            }
            if x + 1 < x1 {
                let pr = img.get_pixel(x + 1, y);
                let lr = cv_rgb_lum(pr[0], pr[1], pr[2]) as f64;
                let dx = (lr - l).abs();
                gx_sum += dx;
                if dx >= 40.0 {
                    high_freq_transitions += 1;
                }
            }
            if y + 1 < y1 {
                let pd = img.get_pixel(x, y + 1);
                let ld = cv_rgb_lum(pd[0], pd[1], pd[2]) as f64;
                let dy = (ld - l).abs();
                gy_sum += dy;
                if dy >= 40.0 {
                    high_freq_transitions += 1;
                }
            }
            if x + 1 < x1 && y + 1 < y1 {
                let pdr = img.get_pixel(x + 1, y + 1);
                let ldr = cv_rgb_lum(pdr[0], pdr[1], pdr[2]) as f64;
                diag_sum += (ldr - l).abs();
            }
        }
    }
    if count < 16 {
        return "mixed".to_string();
    }
    let mean = sum / count as f64;
    let std = ((sum_sq / count as f64) - mean * mean).max(0.0).sqrt();
    let gx = gx_sum / count as f64;
    let gy = gy_sum / count as f64;
    let gdiag = diag_sum / count as f64;
    let hf_ratio = high_freq_transitions as f64 / (2.0 * count as f64);
    let dark_ratio = dark_px as f64 / count as f64;

    if std <= 10.0 && (gx + gy) <= 8.0 {
        return "flat".to_string();
    }
    let dir_aniso = (gx - gy).abs() / (gx + gy).max(1.0);
    if hf_ratio >= 0.16 && (dir_aniso >= 0.35 || gdiag < (gx + gy) * 0.40) {
        return "hatching".to_string();
    }
    if hf_ratio >= 0.18 && dir_aniso < 0.30 {
        return "screentone".to_string();
    }
    if (0.03..=0.32).contains(&dark_ratio) && (gx + gy) >= 12.0 {
        return "lineart".to_string();
    }
    "mixed".to_string()
}

fn detect_censor_bars_in_window(
    img: &image::RgbImage,
    y_off: u32,
    wh: u32,
    existing_blocks: &[miko_core::TextBlock],
) -> Vec<miko_core::RedrawCandidate> {
    let pw = img.width() as usize;
    let ph = img.height() as usize;
    let wu = pw;
    let hu = wh as usize;
    if wu < 40 || hu < 40 {
        return Vec::new();
    }

    let mut out = Vec::new();
    // Inspect dark bars (lum <= 18) and pure-white bars (lum >= 250) separately.
    for is_white in [false, true] {
        let mut mask = vec![0u8; wu * hu];
        for ry in 0..hu {
            let py = y_off as usize + ry;
            let row = ry * wu;
            for rx in 0..wu {
                let p = img.get_pixel(rx as u32, py as u32);
                let l = cv_rgb_lum(p[0], p[1], p[2]);
                let chroma = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
                let hit = if is_white {
                    l >= 251 && chroma <= 4
                } else {
                    l <= 18 && chroma <= 12
                };
                if hit {
                    mask[row + rx] = 255;
                }
            }
        }
        let cc = connected_components(&mask, wu, hu);
        for st in &cc.stats {
            let w = st.width;
            let h = st.height;
            let short_s = w.min(h);
            let long_s = w.max(h);
            if !(6..=44).contains(&short_s) || long_s < 28 {
                continue;
            }
            if long_s * 10 < short_s * 24 {
                continue; // aspect < 2.4 -> not an elongated censor bar
            }
            // Reject panel borders/gutters spanning a large share of page width/height or touching edges
            if w * 100 >= wu * 58 || h * 100 >= ph.min(hu) * 58 {
                continue;
            }
            let x0 = st.left as u32;
            let y0 = y_off + st.top as u32;
            let x1 = (st.left + w) as u32;
            let y1 = y_off + (st.top + h) as u32;
            if x0 < 6 || y0 < 6 || x1 + 6 > img.width() || y1 + 6 > img.height() {
                continue;
            }
            let box_area = (w * h).max(1);
            let fill_ratio = (st.area as f32) / (box_area as f32);
            if fill_ratio < 0.88 {
                continue; // crisp solid rectangular bar only
            }
            let rect = [x0, y0, x1, y1];
            if rect_overlaps_dialogue_block(rect, existing_blocks) {
                continue;
            }

            // Verify high contrast on BOTH long flanks and that the surroundings are NOT uniform white
            // paper (for white bars) and NOT a continuous dark panel frame corner (for dark bars).
            let horiz = w >= h;
            let mut flank_a_sum = 0.0f64;
            let mut flank_b_sum = 0.0f64;
            let mut flank_a_sq = 0.0f64;
            let mut flank_b_sq = 0.0f64;
            let mut fa_cnt = 0usize;
            let mut fb_cnt = 0usize;
            let mut same_polarity_end_ext = 0usize;
            let mut end_probe_cnt = 0usize;

            if horiz {
                for x in x0..x1 {
                    for d in 2..=5u32 {
                        if y0 >= d {
                            let p = img.get_pixel(x, y0 - d);
                            let l = cv_rgb_lum(p[0], p[1], p[2]) as f64;
                            flank_a_sum += l;
                            flank_a_sq += l * l;
                            fa_cnt += 1;
                        }
                        if y1 + d - 1 < img.height() {
                            let p = img.get_pixel(x, y1 + d - 1);
                            let l = cv_rgb_lum(p[0], p[1], p[2]) as f64;
                            flank_b_sum += l;
                            flank_b_sq += l * l;
                            fb_cnt += 1;
                        }
                    }
                }
                // Check short-end 90-degree frame continuity
                for dy in (y0.saturating_sub(18)..y0.saturating_sub(3))
                    .chain((y1 + 3)..(y1 + 18).min(img.height()))
                {
                    for &px in &[x0, x1.saturating_sub(1)] {
                        let p = img.get_pixel(px, dy);
                        let l = cv_rgb_lum(p[0], p[1], p[2]);
                        end_probe_cnt += 1;
                        if (!is_white && l <= 35) || (is_white && l >= 245) {
                            same_polarity_end_ext += 1;
                        }
                    }
                }
            } else {
                for y in y0..y1 {
                    for d in 2..=5u32 {
                        if x0 >= d {
                            let p = img.get_pixel(x0 - d, y);
                            let l = cv_rgb_lum(p[0], p[1], p[2]) as f64;
                            flank_a_sum += l;
                            flank_a_sq += l * l;
                            fa_cnt += 1;
                        }
                        if x1 + d - 1 < img.width() {
                            let p = img.get_pixel(x1 + d - 1, y);
                            let l = cv_rgb_lum(p[0], p[1], p[2]) as f64;
                            flank_b_sum += l;
                            flank_b_sq += l * l;
                            fb_cnt += 1;
                        }
                    }
                }
                for dx in (x0.saturating_sub(18)..x0.saturating_sub(3))
                    .chain((x1 + 3)..(x1 + 18).min(img.width()))
                {
                    for &py in &[y0, y1.saturating_sub(1)] {
                        let p = img.get_pixel(dx, py);
                        let l = cv_rgb_lum(p[0], p[1], p[2]);
                        end_probe_cnt += 1;
                        if (!is_white && l <= 35) || (is_white && l >= 245) {
                            same_polarity_end_ext += 1;
                        }
                    }
                }
            }

            if fa_cnt < 12 || fb_cnt < 12 {
                continue;
            }
            // If short ends continue at 90 degrees with same dark polarity -> panel frame!
            if !is_white && end_probe_cnt > 0 && same_polarity_end_ext * 100 >= end_probe_cnt * 45 {
                continue;
            }
            let ma = flank_a_sum / fa_cnt as f64;
            let mb = flank_b_sum / fb_cnt as f64;
            let sa = ((flank_a_sq / fa_cnt as f64) - ma * ma).max(0.0).sqrt();
            let sb = ((flank_b_sq / fb_cnt as f64) - mb * mb).max(0.0).sqrt();

            let contrast_ok = if is_white {
                // White bar must sit over clearly darker artwork on BOTH sides (never white paper!)
                ma <= 210.0 && mb <= 210.0
            } else {
                // Black bar must contrast sharply against artwork/tone on BOTH sides, and not sit
                // between two completely blank white margins like a stray divider rule.
                ma >= 55.0 && mb >= 55.0 && !(ma >= 245.0 && mb >= 245.0 && sa < 3.0 && sb < 3.0)
            };
            if !contrast_ok {
                continue;
            }

            // Reject dense repeating parallel grids/hatching (if many identical parallel dark bars exist nearby)
            let kind = miko_core::RedrawCandidateKind::CensorBar;
            let source = "cv_censor_bar";
            let art_hint = estimate_rect_art_class_hint(img, rect);
            out.push(miko_core::RedrawCandidate {
                id: miko_core::make_redraw_candidate_id(kind, source, rect),
                kind,
                reason: format!(
                    "{} полоса {}×{} px поверх рисунка (требуется ручная проверка 18+)",
                    if is_white {
                        "Белая"
                    } else {
                        "Тёмная"
                    },
                    w,
                    h
                ),
                source: source.to_string(),
                rect,
                state: miko_core::RedrawCandidateState::Proposed,
                confidence: (0.72 + (fill_ratio - 0.88) * 2.0).clamp(0.70, 0.96),
                ocr_text: None,
                requires_adult_manual_confirm: true,
                speculative_reconstruction: true,
                crosses_strip_seam: false,
                sfx_protect_suggested: false,
                art_class_hint: Some(art_hint),
                seg_mask_b64: None,
            });
        }
    }
    // If more than 6 identical parallel bars fire in one window, it's likely a striped pattern/blinds -> suppress!
    if out.len() > 6 {
        return Vec::new();
    }
    out
}

fn detect_mosaic_in_window(
    img: &image::RgbImage,
    y_off: u32,
    wh: u32,
    existing_blocks: &[miko_core::TextBlock],
) -> Vec<miko_core::RedrawCandidate> {
    let pw = img.width() as usize;
    let hu = wh as usize;
    if pw < 48 || hu < 48 {
        return Vec::new();
    }

    // Search candidate mosaic block sizes b in [6, 8, 10, 12, 16] on a coarse 4px grid.
    // A true mosaic patch consists of contiguous b×b constant-color blocks with:
    //  - very low interior luminance std (<= 6.5) inside each cell,
    //  - strong step contrast on cell boundaries vs cell interiors (>= 2.6x),
    //  - diverse interior block luminance values (>= 4 distinct levels), which rejects
    //    uniform plaid/grids (клетка), halftone screentone dots (растр), and hatching (штриховка).
    // Precompute grayscale luminance once per window for fast multi-phase search.
    let mut lum = vec![0u8; pw * hu];
    for ry in 0..hu {
        let py = y_off + ry as u32;
        let row = ry * pw;
        for rx in 0..pw {
            let p = img.get_pixel(rx as u32, py);
            lum[row + rx] = cv_rgb_lum(p[0], p[1], p[2]);
        }
    }

    let mut best_boxes: Vec<([u32; 4], usize, f32)> = Vec::new();

    for &bs in &[8usize, 10, 12, 6, 16] {
        let step = (bs / 4).max(2);
        let mut offsets = Vec::with_capacity(4);
        let mut o = 0usize;
        while o < bs && offsets.len() < 4 {
            offsets.push(o);
            o += step;
        }
        for &oy in &offsets {
            if hu <= oy + bs * 4 {
                continue;
            }
            let rows = (hu - oy) / bs;
            if rows < 4 {
                continue;
            }
            for &ox in &offsets {
                if pw <= ox + bs * 4 {
                    continue;
                }
                let cols = (pw - ox) / bs;
                if cols < 4 {
                    continue;
                }
                let mut cell_mean = vec![0.0f32; cols * rows];
                let mut cell_flat = vec![false; cols * rows];
                let n_full = (bs * bs) as f64;

                for r in 0..rows {
                    let y0 = oy + r * bs;
                    for c in 0..cols {
                        let x0 = ox + c * bs;
                        let mut sum_full = 0.0f64;
                        let mut sq_full = 0.0f64;
                        let mut min_l = 255u8;
                        let mut max_l = 0u8;
                        for dy in 0..bs {
                            let row = (y0 + dy) * pw + x0;
                            for dx in 0..bs {
                                let l = lum[row + dx];
                                min_l = min_l.min(l);
                                max_l = max_l.max(l);
                                let lf = l as f64;
                                sum_full += lf;
                                sq_full += lf * lf;
                            }
                        }
                        let mean = sum_full / n_full;
                        let std = ((sq_full / n_full) - mean * mean).max(0.0).sqrt();
                        let idx = r * cols + c;
                        cell_mean[idx] = mean as f32;
                        // True quantized mosaic cell: nearly constant pixel values across the whole b×b block
                        // (rejects plaid/grid where a 1px dark line sits on the edge of a white cell -> max-min > 100!)
                        cell_flat[idx] = std <= 5.5 && (max_l - min_l) <= 18;
                    }
                }

                // Mark cells that are flat AND have a sharp luminance step to at least 2 orthogonal neighbors
                let mut mosaic_cell_mask = vec![0u8; cols * rows];
                for r in 1..(rows - 1) {
                    for c in 1..(cols - 1) {
                        let idx = r * cols + c;
                        if !cell_flat[idx] {
                            continue;
                        }
                        let m = cell_mean[idx];
                        let mut flat_nbrs = 0usize;
                        let mut step_nbrs = 0usize;
                        for (nr, nc) in [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)] {
                            let ni = nr * cols + nc;
                            if cell_flat[ni] {
                                flat_nbrs += 1;
                                if (cell_mean[ni] - m).abs() >= 14.0 {
                                    step_nbrs += 1;
                                }
                            }
                        }
                        if flat_nbrs >= 3 && step_nbrs >= 2 {
                            mosaic_cell_mask[idx] = 255;
                        }
                    }
                }

                let cc = connected_components(&mosaic_cell_mask, cols, rows);
                for st in &cc.stats {
                    if st.area < 9 || st.width < 3 || st.height < 3 {
                        continue;
                    }
                    // Count distinct quantized tone buckets (width 14) inside this mosaic component
                    let mut buckets = std::collections::HashSet::new();
                    let mut inner_grad = 0.0f64;
                    let mut inner_cnt = 0usize;
                    let mut edge_grad = 0.0f64;
                    let mut edge_cnt = 0usize;
                    for r in st.top..(st.top + st.height) {
                        for c in st.left..(st.left + st.width) {
                            let ci = r * cols + c;
                            if cc.labels[ci] != st.label {
                                continue;
                            }
                            let q = (cell_mean[ci] / 14.0).floor() as i32;
                            buckets.insert(q);
                            let px0 = ox + c * bs;
                            let ry0 = oy + r * bs;
                            // Interior gradient vs boundary gradient
                            for dy in 1..(bs - 1) {
                                let row = (ry0 + dy) * pw + px0;
                                for dx in 1..(bs - 1) {
                                    inner_grad +=
                                        (lum[row + dx] as f64 - lum[row + dx + 1] as f64).abs();
                                    inner_cnt += 1;
                                }
                            }
                            if c + 1 < cols && px0 + bs < pw {
                                for dy in 0..bs {
                                    let row = (ry0 + dy) * pw + px0;
                                    edge_grad +=
                                        (lum[row + bs - 1] as f64 - lum[row + bs] as f64).abs();
                                    edge_cnt += 1;
                                }
                            }
                        }
                    }
                    // Require >= 4 distinct tone levels (rejects 2-tone checkerboard / plaid!)
                    if buckets.len() < 4 {
                        continue;
                    }
                    let ig = inner_grad / inner_cnt.max(1) as f64;
                    let eg = edge_grad / edge_cnt.max(1) as f64;
                    if eg < 15.0 || eg < (ig.max(1.0) * 3.0) {
                        continue;
                    }

                    let rect = [
                        (ox + st.left * bs) as u32,
                        y_off + (oy + st.top * bs) as u32,
                        (ox + (st.left + st.width) * bs).min(pw) as u32,
                        y_off + (oy + (st.top + st.height) * bs).min(hu) as u32,
                    ];
                    if rect_overlaps_dialogue_block(rect, existing_blocks) {
                        continue;
                    }
                    let score = (eg / ig.max(1.0)).min(25.0) as f32 / 25.0;
                    best_boxes.push((rect, bs, (0.70 + score * 0.26).clamp(0.72, 0.96)));
                }
            }
        }
    }

    // Deduplicate overlapping multi-scale mosaic detections
    best_boxes.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::new();
    for (rect, bs, conf) in best_boxes {
        if out
            .iter()
            .any(|c: &miko_core::RedrawCandidate| rect_u32_iou(c.rect, rect) >= 0.35)
        {
            continue;
        }
        let kind = miko_core::RedrawCandidateKind::Mosaic;
        let source = "cv_mosaic";
        let art_hint = estimate_rect_art_class_hint(img, rect);
        out.push(miko_core::RedrawCandidate {
            id: miko_core::make_redraw_candidate_id(kind, source, rect),
            kind,
            reason: format!(
                "Блочная мозаика (шаг ~{bs} px, {}×{} px; требуется ручная проверка 18+)",
                rect[2] - rect[0],
                rect[3] - rect[1]
            ),
            source: source.to_string(),
            rect,
            state: miko_core::RedrawCandidateState::Proposed,
            confidence: conf,
            ocr_text: None,
            requires_adult_manual_confirm: true,
            speculative_reconstruction: true,
            crosses_strip_seam: false,
            sfx_protect_suggested: false,
            art_class_hint: Some(art_hint),
            seg_mask_b64: None,
        });
    }
    out
}

fn detect_scan_defects_in_window(
    img: &image::RgbImage,
    y_off: u32,
    wh: u32,
    existing_blocks: &[miko_core::TextBlock],
) -> Vec<miko_core::RedrawCandidate> {
    let pw = img.width() as usize;
    let hu = wh as usize;
    if pw < 64 || hu < 64 {
        return Vec::new();
    }

    let mut out = Vec::new();
    // Detect isolated vertical scanner streaks (1..3 px wide, >= 55 px tall) where both immediate
    // left and right flanks (4..8 px away) share the same smooth background tone (eliminating panel frames!).
    let mut x = 8usize;
    while x + 8 < pw {
        let mut run_start: Option<usize> = None;
        for ry in 4..(hu - 4) {
            let py = y_off + ry as u32;
            let c = img.get_pixel(x as u32, py);
            let lc = cv_rgb_lum(c[0], c[1], c[2]) as i32;
            let l1 = img.get_pixel((x - 4) as u32, py);
            let l2 = img.get_pixel((x - 6) as u32, py);
            let r1 = img.get_pixel((x + 4) as u32, py);
            let r2 = img.get_pixel((x + 6) as u32, py);
            let fl = (cv_rgb_lum(l1[0], l1[1], l1[2]) as i32
                + cv_rgb_lum(l2[0], l2[1], l2[2]) as i32)
                / 2;
            let fr = (cv_rgb_lum(r1[0], r1[1], r1[2]) as i32
                + cv_rgb_lum(r2[0], r2[1], r2[2]) as i32)
                / 2;
            let smooth_flanks = (fl - fr).abs() <= 10
                && (cv_rgb_lum(l1[0], l1[1], l1[2]) as i32
                    - cv_rgb_lum(l2[0], l2[1], l2[2]) as i32)
                    .abs()
                    <= 10
                && (cv_rgb_lum(r1[0], r1[1], r1[2]) as i32
                    - cv_rgb_lum(r2[0], r2[1], r2[2]) as i32)
                    .abs()
                    <= 10;
            let bg = (fl + fr) / 2;
            let is_anomaly = smooth_flanks && (lc - bg).abs() >= 55 && bg >= 150;
            if is_anomaly {
                if run_start.is_none() {
                    run_start = Some(ry);
                }
            } else if let Some(rs) = run_start.take() {
                let len = ry - rs;
                if len >= 55 && len * 100 < hu * 85 {
                    // Reject grid/plaid/hatching: verify there isn't a repeating dark line every 6..32px
                    let mut parallel_lines = 0usize;
                    let mid_y = y_off + ((rs + ry) / 2) as u32;
                    let mid_p = img.get_pixel(x as u32, mid_y);
                    let streak_lc = cv_rgb_lum(mid_p[0], mid_p[1], mid_p[2]) as i32;
                    // Real scanner streaks are 1..3 px wide; reject thicker 4+ px panel borders!
                    let mut streak_w = 1usize;
                    for step in 1..=5usize {
                        if x >= step {
                            let pl = img.get_pixel((x - step) as u32, mid_y);
                            if (cv_rgb_lum(pl[0], pl[1], pl[2]) as i32 - streak_lc).abs() <= 30 {
                                streak_w += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    for step in 1..=5usize {
                        if x + step < pw {
                            let pr = img.get_pixel((x + step) as u32, mid_y);
                            if (cv_rgb_lum(pr[0], pr[1], pr[2]) as i32 - streak_lc).abs() <= 30 {
                                streak_w += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if streak_w > 3 {
                        continue;
                    }
                    for shift in [8isize, 12, 16, 20, 24, -8, -12, -16, -20, -24] {
                        let nx = x as isize + shift;
                        if nx >= 2 && (nx as usize) + 2 < pw {
                            let pn = img.get_pixel(nx as u32, mid_y);
                            if (cv_rgb_lum(pn[0], pn[1], pn[2]) as i32 - streak_lc).abs() <= 25 {
                                parallel_lines += 1;
                            }
                        }
                    }
                    // Reject panel-frame edges: check BOTH left & right horizontal continuity at top or bottom
                    let mut is_frame_corner = false;
                    for &ey in &[y_off + rs as u32, y_off + (ry - 1) as u32] {
                        for dir in [-1isize, 1isize] {
                            let mut hits = 0usize;
                            for d in [6isize, 10, 14] {
                                let ex = x as isize + dir * d;
                                if ex >= 0 && (ex as usize) < pw {
                                    let ep = img.get_pixel(ex as u32, ey);
                                    if (cv_rgb_lum(ep[0], ep[1], ep[2]) as i32 - streak_lc).abs()
                                        <= 25
                                    {
                                        hits += 1;
                                    }
                                }
                            }
                            if hits >= 2 {
                                is_frame_corner = true;
                            }
                        }
                    }

                    if parallel_lines < 2 && !is_frame_corner {
                        let rect = [
                            (x.saturating_sub(2)) as u32,
                            y_off + rs as u32,
                            (x + 3).min(pw) as u32,
                            y_off + ry as u32,
                        ];
                        if !rect_overlaps_dialogue_block(rect, existing_blocks)
                            && !out.iter().any(|c: &miko_core::RedrawCandidate| {
                                rect_u32_iou(c.rect, rect) > 0.1
                            })
                        {
                            let kind = miko_core::RedrawCandidateKind::ScanDefect;
                            let source = "cv_scan_defect";
                            out.push(miko_core::RedrawCandidate {
                                id: miko_core::make_redraw_candidate_id(kind, source, rect),
                                kind,
                                reason: format!(
                                    "Полоса/царапина скана длиной {len} px на ровном фоне"
                                ),
                                source: source.to_string(),
                                rect,
                                state: miko_core::RedrawCandidateState::Proposed,
                                confidence: 0.78,
                                ocr_text: None,
                                requires_adult_manual_confirm: false,
                                speculative_reconstruction: false,
                                crosses_strip_seam: false,
                                sfx_protect_suggested: false,
                                art_class_hint: Some("flat".to_string()),
                                seg_mask_b64: None,
                            });
                            x += 4;
                            break;
                        }
                    }
                }
            }
        }
        x += 1;
    }

    // Limit scan defects per window to avoid flooding on noisy scans
    if out.len() > 8 {
        out.truncate(8);
    }
    out
}

/// MA-12.1: Full page candidate detector combining OCR pre-filter candidates with pure-Rust CV
/// detection of censor bars, mosaic, and scan defects. Handles tall long-strip images in bounded
/// overlapping windows (`2048 px`, overlap `512 px`) and merges candidates crossing seams.
pub fn detect_visual_candidates(
    img: &image::RgbImage,
    existing_blocks: &[miko_core::TextBlock],
    ocr_candidates: &[miko_core::RedrawCandidate],
) -> Vec<miko_core::RedrawCandidate> {
    let (pw, ph) = img.dimensions();
    if pw < 24 || ph < 24 {
        return ocr_candidates.to_vec();
    }

    let win_h = 2048u32;
    let overlap = 512u32;
    let mut windows = Vec::new();
    if ph <= win_h + overlap {
        windows.push((0u32, ph));
    } else {
        let mut y = 0u32;
        loop {
            let end = y.saturating_add(win_h).min(ph);
            windows.push((y, end));
            if end == ph {
                break;
            }
            y = end.saturating_sub(overlap);
        }
    }

    let mut collected: Vec<miko_core::RedrawCandidate> = Vec::new();
    for oc in ocr_candidates {
        let mut c = oc.clone();
        if c.art_class_hint.is_none() {
            c.art_class_hint = Some(estimate_rect_art_class_hint(img, c.rect));
        }
        collected.push(c);
    }

    let seams: Vec<u32> = if windows.len() > 1 {
        windows
            .iter()
            .take(windows.len() - 1)
            .map(|&(_, y1)| y1)
            .collect()
    } else {
        Vec::new()
    };

    for (y0, y1) in windows {
        let wh = y1 - y0;
        let mut win_cands = Vec::new();
        win_cands.extend(detect_censor_bars_in_window(img, y0, wh, existing_blocks));
        win_cands.extend(detect_mosaic_in_window(img, y0, wh, existing_blocks));
        win_cands.extend(detect_scan_defects_in_window(img, y0, wh, existing_blocks));

        for mut cand in win_cands {
            if seams.iter().any(|&s| cand.rect[1] < s && cand.rect[3] > s) {
                cand.crosses_strip_seam = true;
            }
            // Merge overlapping detections of same kind across long-strip overlap seams
            if let Some(prev) = collected.iter_mut().find(|p| {
                p.kind == cand.kind
                    && (rect_u32_iou(p.rect, cand.rect) >= 0.30
                        || (y0 > 0
                            && p.rect[3] >= y0
                            && p.rect[0].max(cand.rect[0]) < p.rect[2].min(cand.rect[2])
                            && p.rect[1].max(cand.rect[1]) <= p.rect[3].min(cand.rect[3]) + 16))
            }) {
                let merged_rect = [
                    prev.rect[0].min(cand.rect[0]),
                    prev.rect[1].min(cand.rect[1]),
                    prev.rect[2].max(cand.rect[2]),
                    prev.rect[3].max(cand.rect[3]),
                ];
                if merged_rect != prev.rect {
                    prev.rect = merged_rect;
                    prev.id =
                        miko_core::make_redraw_candidate_id(prev.kind, &prev.source, prev.rect);
                    prev.crosses_strip_seam = true;
                }
                if cand.crosses_strip_seam {
                    prev.crosses_strip_seam = true;
                }
                prev.confidence = prev.confidence.max(cand.confidence);
            } else if !collected
                .iter()
                .any(|p| rect_u32_iou(p.rect, cand.rect) >= 0.45)
            {
                collected.push(cand);
            }
        }
    }

    collected.sort_by(|a, b| {
        a.rect[1]
            .cmp(&b.rect[1])
            .then_with(|| a.rect[0].cmp(&b.rect[0]))
            .then_with(|| a.id.cmp(&b.id))
    });
    collected
}
