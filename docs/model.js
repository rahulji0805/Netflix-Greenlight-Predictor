// Runs the trained LightGBM models in the browser. Same maths as Python; tests/ checks that they agree.
// Tree node: [feature, threshold, left, right, cover]. Leaf: [value, cover].
const isLeaf = n => n.length === 2;
const cover = n => n[n.length - 1];

const leafValue = (n, x) => {
  while (!isLeaf(n)) n = x[n[0]] <= n[1] ? n[2] : n[3];
  return n[0];
};
export const rawScore = (trees, x) => trees.reduce((s, t) => s + leafValue(t, x), 0);
const sigmoid = v => 1 / (1 + Math.exp(-v));

export function toVector(meta, idea) {
  const v = {
    is_movie: +(idea.type === 'MOVIE'), runtime: idea.runtime, title_age: 0,
    seasons: idea.type === 'MOVIE' ? 0 : idea.seasons, num_genres: idea.genres.length,
    cast_size: idea.cast_size, star_power: idea.star_power, director_exp: idea.director_exp,
    is_US: +idea.countries.includes('US'), is_India: +idea.countries.includes('IN'),
    is_other: +idea.countries.some(c => c !== 'US' && c !== 'IN'),
  };
  const key = s => s.replace(/\W/g, '_');
  for (const g of idea.genres) v['genre_' + key(g)] = 1;
  v['rating_' + key(idea.rating)] = 1;
  return meta.features.map(f => v[f] ?? 0);
}

export function predict(m, x) {
  return {
    probability: sigmoid(m.calibration.slope * rawScore(m.classifier, x) + m.calibration.intercept),
    score: rawScore(m.regressor, x),
  };
}

// Exact TreeSHAP (Lundberg et al., 2018): how much each feature moves the log-odds.
export function shap(trees, x) {
  const phi = new Float64Array(x.length);

  const extend = (path, z, o, f) => {
    const p = path.map(e => ({ ...e })), l = p.length;
    p.push({ f, z, o, w: l ? 0 : 1 });
    for (let i = l - 1; i >= 0; i--) {
      p[i + 1].w += o * p[i].w * (i + 1) / (l + 1);
      p[i].w = z * p[i].w * (l - i) / (l + 1);
    }
    return p;
  };
  const unwind = (path, k) => {
    const p = path.map(e => ({ ...e })), l = p.length - 1, { z, o } = p[k];
    let next = p[l].w;
    for (let i = l - 1; i >= 0; i--) {
      if (o) {
        const w = p[i].w;
        p[i].w = next * (l + 1) / ((i + 1) * o);
        next = w - p[i].w * z * (l - i) / (l + 1);
      } else p[i].w = p[i].w * (l + 1) / (z * (l - i));
    }
    for (let i = k; i < l; i++) Object.assign(p[i], { f: p[i + 1].f, z: p[i + 1].z, o: p[i + 1].o });
    p.pop();
    return p;
  };
  const walk = (n, path, z, o, f) => {
    path = extend(path, z, o, f);
    if (isLeaf(n)) {
      for (let i = 1; i < path.length; i++) {
        const w = unwind(path, i).reduce((s, e) => s + e.w, 0);
        phi[path[i].f] += w * (path[i].o - path[i].z) * n[0];
      }
      return;
    }
    const goLeft = x[n[0]] <= n[1], hot = goLeft ? n[2] : n[3], cold = goLeft ? n[3] : n[2];
    let iz = 1, io = 1;
    const k = path.findIndex(e => e.f === n[0]);
    if (k > 0) { iz = path[k].z; io = path[k].o; path = unwind(path, k); }
    walk(hot, path, iz * cover(hot) / cover(n), io, n[0]);
    walk(cold, path, iz * cover(cold) / cover(n), 0, n[0]);
  };
  for (const t of trees) if (!isLeaf(t)) walk(t, [], 1, 1, -1);
  return phi;
}
