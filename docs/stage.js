// The theatre: velvet curtain, hanging signal lamp, and the catalogue as dust that settles into a 3D chart.
import * as T from './vendor/three.min.js';

const { lerp, clamp, smoothstep } = T.MathUtils;
const BG = 0x170f16, W = 13, scoreY = s => (s - 7) * 0.78 + 0.5;

export function createStage({ canvas, labels, catalogue, colours, reduced, pretty }) {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.toneMapping = T.ACESFilmicToneMapping;
  const scene = new T.Scene();
  scene.background = new T.Color(BG);
  scene.fog = new T.Fog(BG, 14, 34);
  const pm = new T.PMREMGenerator(renderer);
  scene.environment = pm.fromScene(new T.RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.32;
  const camera = new T.PerspectiveCamera(38, 1, 0.1, 80);
  const key = new T.SpotLight(0xffe6c4, 160, 40, 0.5, 0.8);
  key.position.set(5, 9, 11);
  scene.add(key, key.target);

  const sig = new T.Color(colours.amber), sigTarget = sig.clone();

  // ---- floor
  const floor = new T.Mesh(new T.CircleGeometry(40, 48), new T.MeshStandardMaterial({ color: 0x3a2030, roughness: 0.45, metalness: 0.1 }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -5;
  scene.add(floor);

  // ---- curtain: two cloths whose folds bunch up as they open
  const uCurtain = { uOpen: { value: 0 }, uTime: { value: 0 }, uSig: { value: sig }, uLamp: { value: new T.Vector3() }, uGlow: { value: 1 }, uHalf: { value: 11 } };
  const cloth = side => {
    const m = new T.Mesh(new T.PlaneGeometry(1, 1, 220, 24), new T.ShaderMaterial({
      side: T.DoubleSide, uniforms: { ...uCurtain, uSide: { value: side } },
      vertexShader: `uniform float uOpen,uTime,uSide,uHalf; varying vec3 vP,vN; varying float vY;
        vec3 at(vec2 u){
          float full=uHalf, w=mix(full,full*.2,uOpen);
          float sag=uOpen*(1.-u.y)*u.y*full*.22*u.x;                       // tie-back curve
          float ph=u.x*(10.+full*3.6)+sin(u.y*3.+uTime*.5)*.35+sin(u.x*9.)*1.4;
          float amp=mix(.26,.5,uOpen)*(.75+.25*sin(u.x*21.))*(.55+.45*(1.-u.y));
          float x=uSide*(full-w*u.x+sag*1.2);
          float z=-5.+sin(ph)*amp+sin(uTime*.7+u.x*6.)*.08*(1.-u.y);
          return vec3(x,-5.1+u.y*16.,z);
        }
        void main(){ vec2 u=uv; vec3 p=at(u), a=at(u+vec2(.0015,0.)), b=at(u+vec2(0.,.01));
          vN=normalize(cross(a-p,b-p)); vP=p; vY=u.y; gl_Position=projectionMatrix*viewMatrix*vec4(p,1.); }`,
      fragmentShader: `uniform vec3 uSig,uLamp; uniform float uGlow; varying vec3 vP,vN; varying float vY;
        void main(){ vec3 n=normalize(vN); if(n.z<0.) n=-n;
          vec3 L=normalize(vec3(.35,.5,.8)), V=normalize(cameraPosition-vP), toLamp=uLamp-vP;
          float d=max(dot(n,L),0.), lamp=max(dot(n,normalize(toLamp)),0.)*26./(6.+dot(toLamp,toLamp));
          float sheen=pow(1.-max(dot(n,V),0.),3.);
          vec3 base=vec3(.20,.035,.125);
          vec3 c=base*(.10+.95*d*d)+vec3(.42,.12,.28)*sheen*.35+uSig*lamp*.30*uGlow*(.35+base*3.);
          c*=mix(.55,1.,smoothstep(0.,.35,vY))*mix(1.,.35,smoothstep(.65,1.,vY));
          gl_FragColor=vec4(c,1.); 
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    }));
    m.frustumCulled = false;
    scene.add(m);
    return m;
  };
  cloth(-1); cloth(1);

  // ---- lamp
  const pivot = new T.Group(), lamp = new T.Group();
  scene.add(pivot);
  pivot.add(lamp);
  const enamel = new T.MeshPhysicalMaterial({ color: 0xeadfc6, roughness: 0.32, clearcoat: 0.8, clearcoatRoughness: 0.2 });
  const iron = new T.MeshStandardMaterial({ color: 0x2a1a25, roughness: 0.5, metalness: 0.5 });
  const rounded = (w, h, r) => {
    const s = new T.Shape(), x = -w / 2, y = -h / 2;
    s.moveTo(x + r, y); s.lineTo(x + w - r, y); s.absarc(x + w - r, y + r, r, -Math.PI / 2, 0);
    s.lineTo(x + w, y + h - r); s.absarc(x + w - r, y + h - r, r, 0, Math.PI / 2);
    s.lineTo(x + r, y + h); s.absarc(x + r, y + h - r, r, Math.PI / 2, Math.PI);
    s.lineTo(x, y + r); s.absarc(x + r, y + r, r, Math.PI, Math.PI * 1.5);
    return s;
  };
  const add = (geo, mat, x = 0, y = 0, z = 0) => { const m = new T.Mesh(geo, mat); m.position.set(x, y, z); lamp.add(m); return m; };
  const slab = (w, h, r, d) => new T.ExtrudeGeometry(rounded(w, h, r), { depth: d, bevelEnabled: true, bevelSize: 0.06, bevelThickness: 0.06, bevelSegments: 5, curveSegments: 20 });
  add(slab(1.55, 4.1, 0.6, 0.8), enamel, 0, 0, -0.45);
  add(slab(1.22, 3.78, 0.5, 0.06), iron, 0, 0, 0.4);
  add(new T.CylinderGeometry(0.3, 0.42, 0.3, 32), iron, 0, 2.25);
  add(new T.CylinderGeometry(0.05, 0.05, 9, 12), iron, 0, 6.8);
  add(new T.CylinderGeometry(0.42, 0.3, 0.22, 32), iron, 0, -2.2);

  const glowTex = (() => {
    const c = document.createElement('canvas'); c.width = c.height = 128;
    const g = c.getContext('2d'), r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.25, 'rgba(255,255,255,.35)'); r.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = r; g.fillRect(0, 0, 128, 128);
    return new T.CanvasTexture(c);
  })();
  const lenses = Object.entries({ red: 1.2, amber: 0, green: -1.2 }).map(([name, y]) => {
    const colour = new T.Color(colours[name]);
    const glass = new T.MeshPhysicalMaterial({ color: colour.clone().multiplyScalar(0.05), emissive: colour.clone().multiply(new T.Color(1, 0.62, 0.9)), emissiveIntensity: 0, roughness: 0.25, clearcoat: 1, clearcoatRoughness: 0.1, envMapIntensity: 0.6 });
    const dome = add(new T.SphereGeometry(0.48, 48, 20, 0, Math.PI * 2, 0, Math.PI / 2), glass, 0, y, 0.5);
    dome.rotation.x = Math.PI / 2;
    dome.scale.y = 0.42;
    for (const r of [0.16, 0.3, 0.42]) { // pressed rings in the glass
      const ring = add(new T.TorusGeometry(r, 0.012, 8, 48), glass, 0, y, 0.5 + 0.42 * Math.sqrt(0.2304 - r * r) + 0.002);
      ring.renderOrder = 1;
    }
    add(new T.TorusGeometry(0.51, 0.045, 12, 56), enamel, 0, y, 0.52);
    const visor = add(new T.CylinderGeometry(0.57, 0.53, 0.72, 48, 1, true, Math.PI * 0.42, Math.PI * 1.16),
      new T.MeshStandardMaterial({ color: 0x2a1a25, roughness: 0.55, metalness: 0.3, side: T.DoubleSide }), 0, y, 0.84);
    visor.rotation.x = Math.PI / 2;
    const glow = new T.Sprite(new T.SpriteMaterial({ map: glowTex, color: colour, blending: T.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0, fog: false }));
    glow.position.set(0, y, 0.95);
    glow.scale.setScalar(4.6);
    lamp.add(glow);
    return { name, y, glass, glow, level: 0, target: 0 };
  });
  const bulb = new T.PointLight(sig, 26, 26, 1.6);
  bulb.position.z = 2.6;
  lamp.add(bulb);

  // the beam
  const beam = new T.Mesh(new T.ConeGeometry(2.7, 11, 48, 1, true).translate(0, -5.5, 0), new T.ShaderMaterial({
    transparent: true, depthWrite: false, side: T.DoubleSide, blending: T.AdditiveBlending, uniforms: { uSig: { value: sig }, uGlow: uCurtain.uGlow },
    vertexShader: `varying float vD; varying vec3 vN,vV; void main(){ vD=-position.y/11.; vec4 p=modelViewMatrix*vec4(position,1.); vN=normalMatrix*normal; vV=-p.xyz; gl_Position=projectionMatrix*p; }`,
    fragmentShader: `uniform vec3 uSig; uniform float uGlow; varying float vD; varying vec3 vN,vV;
      void main(){ float e=pow(abs(dot(normalize(vN),normalize(vV))),1.6); gl_FragColor=vec4(uSig,e*pow(1.-vD,2.)*.20*uGlow); }`,
  }));
  beam.rotation.set(-0.95, 0, -0.75, 'ZXY');
  lamp.add(beam);

  // ---- catalogue dust
  const { points, genres } = catalogue, n = points.length, gap = W / genres.length;
  const colX = i => (i + 0.5) * gap - W / 2;
  const cloud = new Float32Array(n * 3), chart = new Float32Array(n * 3), extra = new Float32Array(n * 2);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  points.forEach(([g, score, year], i) => {
    cloud.set([(rnd() - 0.5) * 24, rnd() * 13 - 5, rnd() * 15 - 4.5], i * 3);
    chart.set([colX(g) + (rnd() - 0.5) * gap * 0.62, scoreY(score + (rnd() - 0.5) * 0.09), clamp((year - 2012) / 10, -1, 1) * 1.7 + (rnd() - 0.5) * 0.35], i * 3);
    extra.set([score >= 7 ? 1 : 0, rnd()], i * 2);
  });
  const dustGeo = new T.BufferGeometry();
  dustGeo.setAttribute('position', new T.BufferAttribute(cloud, 3));
  dustGeo.setAttribute('aChart', new T.BufferAttribute(chart, 3));
  dustGeo.setAttribute('aExtra', new T.BufferAttribute(extra, 2));
  const uDust = { uMix: { value: 0 }, uTime: uCurtain.uTime, uSig: { value: sig }, uScale: { value: 1 }, uFade: { value: 1 } };
  const dust = new T.Points(dustGeo, new T.ShaderMaterial({
    transparent: true, depthWrite: false, blending: T.AdditiveBlending, uniforms: uDust,
    vertexShader: `attribute vec3 aChart; attribute vec2 aExtra; uniform float uMix,uTime,uScale; varying float vHit,vMix,vS;
      void main(){ float s=aExtra.y, k=smoothstep(s*.45,s*.45+.55,uMix); vHit=aExtra.x; vMix=k; vS=s;
        vec3 a=position+vec3(sin(uTime*.12+s*40.),sin(uTime*.17+s*70.),cos(uTime*.1+s*55.))*.5;
        vec3 p=mix(a,aChart,k); float arc=sin(k*3.1416); p.xz+=vec2(cos(s*6.28),sin(s*6.28))*arc*1.6;
        vec4 m=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*m;
        gl_PointSize=uScale*mix(.028+.03*s,.062+.028*aExtra.x,k)/-m.z; }`,
    fragmentShader: `uniform vec3 uSig; uniform float uFade; varying float vHit,vMix,vS;
      void main(){ float d=length(gl_PointCoord-.5); if(d>.5) discard;
        vec3 loose=mix(vec3(.95,.82,.62),uSig,.55), set=mix(vec3(.52,.24,.42),vec3(1.,.9,.68),vHit);
        gl_FragColor=vec4(mix(loose,set,vMix), smoothstep(.5,.12,d)*mix(.16+.4*vS,.42+.5*vHit,vMix)*uFade);
        #include <colorspace_fragment>
      }`,
  }));
  dust.frustumCulled = false;
  scene.add(dust);

  // the 7.0 line, a sheet of light across all columns
  const sheet = new T.Mesh(new T.PlaneGeometry(W + 0.6, 4.6), new T.MeshBasicMaterial({ color: 0xf1e7d0, transparent: true, opacity: 0, side: T.DoubleSide, depthWrite: false }));
  sheet.rotation.x = -Math.PI / 2;
  sheet.position.y = scoreY(7);
  scene.add(sheet);
  // your idea
  const you = new T.Mesh(new T.SphereGeometry(0.17, 24, 16), new T.MeshBasicMaterial({ color: sig, transparent: true }));
  const youGlow = new T.Sprite(new T.SpriteMaterial({ map: glowTex, blending: T.AdditiveBlending, depthWrite: false, transparent: true }));
  youGlow.scale.setScalar(1.3);
  you.add(youGlow);
  scene.add(you);
  const youTarget = new T.Vector3(0, scoreY(6.5), 2.1);

  // ---- labels, projected from 3D
  const tag = (text, cls) => { const s = document.createElement('span'); s.textContent = text; if (cls) s.className = cls; labels.append(s); return s; };
  const genreTags = genres.map((g, i) => ({ el: tag(pretty(g.name)), at: new T.Vector3(colX(i) - 0.05, scoreY(3.3), 2.1), i }));
  const lineTag = { el: tag('IMDb 7.0'), at: new T.Vector3(-W / 2 - 0.3, scoreY(7), 2.3) };
  const youTag = tag('Your idea', 'you'), v = new T.Vector3();
  const pin = (el, at, opacity, turn, dx = 0, dy = 0) => {
    el.style.opacity = opacity;
    if (opacity < 0.01) return;
    v.copy(at).project(camera);
    el.style.transform = `translate(${(v.x * 0.5 + 0.5) * width + dx}px,${(-v.y * 0.5 + 0.5) * height + dy}px) rotate(${turn}deg)${turn ? " translateX(-100%)" : ""}`;
  };

  // ---- state
  let width = 1, height = 1, narrow = false, stops = [0, 1, 2, 3], angle = 0, speed = 0, sweep = 0, scroll = 0, mx = 0, my = 0, last = 0, started = 0;
  const sections = [...document.querySelectorAll('main > section')];
  const reach = z => Math.tan(camera.fov * Math.PI / 360) * z * camera.aspect;
  function resize() {
    width = innerWidth; height = innerHeight; narrow = width < 860;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    uDust.uScale.value = renderer.domElement.height / Math.tan(camera.fov * Math.PI / 360) * 0.5;
    stops = sections.map(s => s.offsetTop);
  }
  new ResizeObserver(resize).observe(document.body);
  addEventListener('resize', resize);
  addEventListener('pointermove', e => { mx = e.clientX / width * 2 - 1; my = e.clientY / height * 2 - 1; }, { passive: true });
  resize();

  const position = () => { // 0 intro, 1 desk, 2 catalogue, 3 checks, continuous in between
    const y = scrollY;
    for (let i = stops.length - 1; i >= 0; i--) if (y >= stops[i]) {
      const next = stops[i + 1];
      if (!next) return i;
      const run = Math.min(next - stops[i], height); // blend during the last screen of a section
      return i + clamp((y - (next - run)) / run, 0, 1);
    }
    return 0;
  };

  const eye = new T.Vector3(), look = new T.Vector3(), lampAt = new T.Vector3();
  function frame(now) {
    const t = now / 1000, dt = Math.min(t - last, 0.05);
    last = t;
    started ||= t;
    const ease = k => (reduced ? 1 : 1 - Math.exp(-dt * k));
    scroll = lerp(scroll, position(), ease(7));
    uCurtain.uTime.value = reduced ? 0 : t;

    const chartK = smoothstep(scroll, 1.15, 1.85) * (1 - smoothstep(scroll, 2.2, 2.8));
    const end = smoothstep(scroll, 2.3, 2.95);
    const intro = reduced ? 1 : smoothstep(t - started, 0.3, 2.6);
    uCurtain.uOpen.value = intro * (1 - end);
    uCurtain.uHalf.value = reach(17.5) * 1.12 + chartK * (1 - end) * 9;
    const glow = uCurtain.uGlow.value = 1 - chartK * 0.75 - end * 0.35;

    // camera
    const far = narrow ? 15.5 : 12.5, orbit = (scroll - 2) * 0.55;
    const chartDist = Math.max(16.5, (W / 2 + 1.1) / (Math.tan(camera.fov * Math.PI / 360) * camera.aspect));
    eye.set(mx * 0.5, 0.6 - my * 0.3, far).lerp(v.set(Math.sin(orbit + mx * 0.12) * chartDist, 2.4 - my * 0.6, Math.cos(orbit) * chartDist), chartK);
    look.set(0, 0.2, 0).lerp(v.set(0, narrow ? 0.6 : 1.15, 0), chartK);
    camera.position.lerp(eye, last === t && now < 100 ? 1 : ease(5));
    camera.lookAt(look);

    // lamp: right of the form, lifted away for the chart
    lampAt.set(narrow ? 0 : reach(12.5) * lerp(0.5, 0.55, scroll), narrow ? 7.5 : lerp(5.6, 7.3, clamp(scroll, 0, 1)), 0);
    lampAt.y += chartK * 9 + end * 9;
    pivot.position.copy(lampAt);
    lamp.position.y = -5.2;
    lamp.scale.setScalar(narrow ? 0.64 : lerp(1.18, 0.78, clamp(scroll, 0, 1)));
    lamp.rotation.y = -0.38 + mx * 0.18;
    const drop = reduced ? 0 : (1 - smoothstep(t - started, 0.9, 2.2)) * 6;
    pivot.position.y += drop;
    speed += (-angle * 14 - speed * 1.1 + Math.sin(t * 0.8) * 0.05) * dt;
    if (!reduced) angle += speed * dt;
    pivot.rotation.z = angle;

    // lights: quick run through the lenses, then settle
    sweep = Math.max(0, sweep - dt);
    lenses.forEach((l, i) => {
      const running = sweep > 0.15 ? +(Math.floor((sweep - 0.15) / 0.09) % 3 === i) : l.target;
      l.level = lerp(l.level, running, ease(running ? 22 : 11));
      l.glass.emissiveIntensity = l.level * 1.25;
      l.glow.material.opacity = l.level * 0.55;
      if (l.target) bulb.position.y = beam.position.y = lerp(bulb.position.y, l.y, ease(10));
    });
    beam.position.z = 0.8;
    sig.lerp(sigTarget, ease(6));
    bulb.color.copy(sig);
    bulb.intensity = 26 * glow * (sweep > 0.15 ? 0.4 : 1);
    lamp.getWorldPosition(uCurtain.uLamp.value);
    uCurtain.uLamp.value.z += 1.6;

    // chart
    uDust.uMix.value = chartK;
    uDust.uFade.value = 1 - end * 0.6;
    sheet.material.opacity = smoothstep(chartK, 0.6, 1) * 0.1;
    you.position.lerp(youTarget, ease(5));
    you.visible = chartK > 0.5;
    you.material.color.copy(sig);
    you.scale.setScalar(smoothstep(chartK, 0.6, 1) * (reduced ? 1 : 1 + Math.sin(t * 3) * 0.12));
    youGlow.material.color.copy(sig);

    camera.updateMatrixWorld();
    const show = smoothstep(chartK, 0.75, 1);
    for (const g of genreTags) pin(g.el, g.at, narrow && g.i % 3 !== 0 && g.i !== genres.length - 1 ? 0 : show, -48);
    pin(lineTag.el, lineTag.at, narrow ? 0 : show, 0, -30, -26);
    pin(youTag, you.position, show, 0, you.position.x > 2 ? -youTag.offsetWidth - 14 : 16, -36);

    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  let current = '';
  return {
    signal(name) {
      sigTarget.set(colours[name]);
      lenses.forEach(l => (l.target = +(l.name === name)));
      if (current && name !== current) { sweep = reduced ? 0 : 0.7; speed += 0.55; }
      else speed += 0.08;
      current = name;
    },
    place(chosen, score) { // stands in its first genre that has a column
      const i = genres.findLastIndex(g => chosen.includes(g.name));
      youTarget.set(i < 0 ? 0 : colX(i), scoreY(score), 2.1);
    },
  };
}
