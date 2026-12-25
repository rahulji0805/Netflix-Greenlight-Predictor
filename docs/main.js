import { predict, shap, toVector } from './model.js';

const $ = id => document.getElementById(id);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SIGNAL = { red: '#ff5a4d', amber: '#ffb02e', green: '#38e08a' };
const pretty = g => ({ documentation: 'documentary', scifi: 'sci-fi' }[g] || g);
const pct = v => Math.round(v * 100) + '%';

const data = await (await fetch('data.json')).json();
const { meta, model } = data;
$('demo').hidden = !meta.demo;

// ---- form
const chip = g => {
  const l = document.createElement('label'), i = document.createElement('input'), s = document.createElement('span');
  Object.assign(i, { type: 'checkbox', name: 'genre', value: g, checked: g === 'crime' || g === 'drama' });
  s.textContent = pretty(g);
  l.append(i, s);
  return l;
};
$('genres').append(...meta.genres.map(chip));
$('rating').append(...meta.ratings.map(r => new Option(r === 'Unknown' ? 'Not rated yet' : r, r)));
if (meta.ratings.includes('TV-MA')) $('rating').value = 'TV-MA';

const form = $('form');
const checked = n => [...form.querySelectorAll(`[name=${n}]:checked`)].map(e => e.value);
function readIdea() {
  return {
    type: checked('type')[0], genres: checked('genre'), countries: checked('country'), rating: $('rating').value,
    runtime: +$('runtime').value, seasons: +$('seasons').value, cast_size: +$('cast').value,
    star_power: meta.star_levels[+checked('stars')[0]], director_exp: +checked('director')[0],
  };
}

// ---- verdict
const FIXED = {
  is_movie: i => (i.type === 'MOVIE' ? 'It is a film' : 'It is a show'), runtime: i => `${i.runtime} minutes long`,
  title_age: () => 'Brand new', seasons: i => (i.type === 'MOVIE' ? 'No seasons' : `${i.seasons} season${i.seasons > 1 ? 's' : ''}`),
  num_genres: i => `${i.genres.length} genre${i.genres.length === 1 ? '' : 's'}`, cast_size: i => `Cast of ${i.cast_size}`,
  star_power: () => ['Newcomer leads', 'Familiar leads', 'Regulars in the lead'][+checked('stars')[0]],
  director_exp: () => 'Director’s track record', is_US: i => (i.countries.includes('US') ? 'Made in the US' : 'Not a US production'),
  is_India: i => (i.countries.includes('IN') ? 'Made in India' : 'Not an Indian production'),
  is_other: i => (i.countries.includes('XX') ? 'Made elsewhere' : 'No other country involved'),
};
function reason(f, x, idea) {
  if (FIXED[f]) return FIXED[f](idea);
  const [kind, ...rest] = f.split('_'), name = rest.join(kind === 'genre' ? '_' : '-');
  if (kind === 'rating') return x ? `Rated ${name}` : `Not rated ${name}`;
  return x ? `Genre: ${pretty(name)}` : `No ${pretty(name)} in it`;
}

let stage = null, shown = 0;
function countTo(v) {
  const from = shown, t0 = performance.now();
  shown = v;
  const step = t => {
    if (shown !== v) return;
    const k = reduced ? 1 : Math.min((t - t0) / 600, 1);
    $('chance').textContent = pct(from + (v - from) * (1 - (1 - k) ** 3));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function update() {
  const idea = readIdea(), film = idea.type === 'MOVIE';
  $('seasons-row').style.visibility = film ? 'hidden' : '';
  $('runtime-o').textContent = idea.runtime + ' min';
  $('seasons-o').textContent = idea.seasons;
  $('cast-o').textContent = idea.cast_size;

  const x = toVector(meta, idea), { probability: p, score } = predict(model, x);
  const colour = p >= 0.5 ? 'green' : p >= meta.hit_rate ? 'amber' : 'red';
  $('word').textContent = { green: 'Greenlight', amber: 'Maybe', red: 'Pass' }[colour];
  $('note').textContent = {
    green: 'More likely than not to reach 7.0.',
    amber: `Better odds than an average title (${pct(meta.hit_rate)}), but under even.`,
    red: `Worse odds than an average title (${pct(meta.hit_rate)}).`,
  }[colour];
  $('mini').firstChild.textContent = $('word').textContent;
  $('mini').lastChild.textContent = pct(p);
  countTo(p);
  $('imdb').textContent = score.toFixed(1);
  document.documentElement.style.setProperty('--sig', SIGNAL[colour]);

  const phi = [...shap(model.classifier, x)].map((v, i) => [v, i]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 5);
  const top = Math.abs(phi[0][0]) || 1;
  $('why').replaceChildren(...phi.map(([v, i]) => {
    const li = document.createElement('li'), s = document.createElement('span'), bar = document.createElement('i');
    li.className = v < 0 ? 'down' : 'up';
    s.textContent = reason(meta.features[i], x[i], idea);
    bar.style.setProperty('--w', Math.abs(v) / top * 50 + '%');
    bar.setAttribute('role', 'img');
    bar.setAttribute('aria-label', v < 0 ? 'hurts' : 'helps');
    li.append(s, bar);
    return li;
  }));
  stage?.signal(colour);
  stage?.place(idea.genres, score);
}

form.addEventListener('input', e => {
  if (e.target.name === 'type') {
    const film = e.target.value === 'MOVIE', r = $('runtime');
    r.max = film ? 240 : 120; r.min = film ? 40 : 5; r.value = film ? 110 : 45;
    r.previousElementSibling.firstChild.textContent = film ? 'Runtime ' : 'Episode length ';
  }
  update();
});
form.addEventListener('submit', e => e.preventDefault());

// ---- catalogue and checks
const cols = data.catalogue.genres, best = cols.at(-1), worst = cols[0];
$('cat-text').textContent = `${data.catalogue.points.length.toLocaleString('en')} titles, one column per genre, height is the IMDb score. ` +
  `Bright dots clear the 7.0 line. ${pct(best.rate)} of ${pretty(best.name)} titles do, against ${pct(worst.rate)} for ${pretty(worst.name)}. The flag marks your idea.`;
$('tests').replaceChildren(...data.checks.map(c => {
  const li = document.createElement('li'), s = document.createElement('span'), i = document.createElement('i'), b = document.createElement('b');
  if (c.cheat) li.className = 'cheat';
  s.textContent = c.label;
  i.style.setProperty('--w', Math.max(0, (c.auc - 0.5) * 200) + '%');
  b.textContent = c.auc.toFixed(2);
  li.append(s, i, b);
  return li;
}));
$('versus').textContent = data.versus;
const seen = new IntersectionObserver(es => es.forEach(e => e.target.style.setProperty('--on', +e.isIntersecting)), { threshold: 0.3 });
seen.observe($('tests'));

addEventListener('pointermove', e => {
  const s = document.documentElement.style;
  s.setProperty('--mx', (e.clientX / innerWidth * 2 - 1).toFixed(3));
  s.setProperty('--my', (e.clientY / innerHeight * 2 - 1).toFixed(3));
}, { passive: true });

update();
try {
  const { createStage } = await import('./stage.js');
  stage = createStage({ canvas: $('stage'), labels: $('labels'), catalogue: data.catalogue, colours: SIGNAL, reduced, pretty });
  update();
} catch (e) {
  console.warn('3D stage unavailable, the page works without it.', e); // no WebGL
}
