/* 3D viewers for the portfolio. Lighting, camera and colour maps for the cars follow
   GeoTransolver/webapp/app.py. Needs THREE (r128) and OrbitControls. */
(function () {
  "use strict";

  const buffer = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;

  function stage(container, fov, still) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xffffff);
    const camera = new THREE.PerspectiveCamera(fov, 1, 0.01, 2000);
    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: !!still });
    renderer.setPixelRatio(still ? 1 : window.devicePixelRatio);
    container.appendChild(renderer.domElement);
    scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const key = new THREE.DirectionalLight(0xffffff, 0.9);
    key.position.set(-1, 1.6, 2);
    const fill = new THREE.DirectionalLight(0xffffff, 0.4);
    fill.position.set(1, 0.5, -1.5);
    scene.add(key, fill);
    const lights = scene.children.slice();
    const exposure = levels => lights.forEach((l, i) => { l.intensity = levels[i]; });
    const resize = (w, h) => {
      renderer.setSize(w || container.clientWidth, h || container.clientHeight);
      camera.aspect = (w || container.clientWidth) / (h || container.clientHeight);
      camera.updateProjectionMatrix();
    };
    return { scene, camera, renderer, resize, exposure };
  }

  /* drag to rotate; wheel zoom only after a click, so scrolling the page is not captured */
  function orbit(st, onGrab) {
    const controls = new THREE.OrbitControls(st.camera, st.renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enableZoom = false;
    const el = st.renderer.domElement;
    el.addEventListener("pointerdown", () => { controls.enableZoom = true; onGrab(); });
    el.addEventListener("pointerleave", () => { controls.enableZoom = false; });
    return controls;
  }

  function whileVisible(container, tick) {
    let visible = false, id = 0;
    const loop = t => { tick(t); if (visible) id = requestAnimationFrame(loop); };
    new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      cancelAnimationFrame(id);
      if (visible) id = requestAnimationFrame(loop);
    }).observe(container);
  }

  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ------------------------------------------------------------------ cars */
  const FIELDS = {
    pred_velocity: { label: "Predicted velocity", stream: "pred", cmap: "viridis", unit: "Speed (m/s)" },
    gt_velocity: { label: "Solver velocity", stream: "gt", cmap: "viridis", unit: "Speed (m/s)" },
    err_velocity: { label: "Velocity error", stream: "gt", cmap: "inferno", unit: "Speed error (m/s)" },
    pred_pressure: { label: "Predicted pressure", cmap: "coolwarm", unit: "Pressure (m²/s²)" },
    gt_pressure: { label: "Solver pressure", cmap: "coolwarm", unit: "Pressure (m²/s²)" },
    err_pressure: { label: "Pressure error", cmap: "inferno", unit: "Pressure error (m²/s²)" },
  };

  function carScene(st, data) {
    let mesh = null, lines = null;
    const drop = o => { if (o) { st.scene.remove(o); o.geometry.dispose(); o.material.dispose(); } };

    function show(carIndex, fieldKey) {
      const car = data.cases[carIndex], f = FIELDS[fieldKey];
      drop(mesh); drop(lines); lines = null;
      // app lighting for the grey body; dimmer on pressure so surface colours match the colour bar
      st.exposure(f.stream ? [0.7, 0.9, 0.4] : [0.62, 0.42, 0.18]);

      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffer(car.pos)), 3));
      geo.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer(car.faces)), 1));
      const rgba = new Uint8Array(buffer(car.colors[f.stream ? "body" : fieldKey]));
      geo.setAttribute("color", new THREE.BufferAttribute(rgba, 4, true));
      geo.computeVertexNormals();
      mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial(
        { vertexColors: true, side: THREE.DoubleSide, roughness: 0.85, metalness: 0 }));
      st.scene.add(mesh);

      if (f.stream) {
        const s = car.streams[f.stream];
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffer(s.pos)), 3));
        g.setAttribute("color", new THREE.BufferAttribute(new Uint8Array(buffer(s.colors[fieldKey])), 4, true));
        lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true }));
        st.scene.add(lines);
      }
      return { car, field: f, range: car.clims[fieldKey], stops: data.stops[f.cmap] };
    }

    function frame(distance, direction) {
      const box = new THREE.Box3().setFromObject(mesh);
      const size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3());
      const dir = new THREE.Vector3(...(direction || [0.7, 0.35, -0.9])).normalize();
      st.camera.position.copy(centre).addScaledVector(dir, Math.max(size.x, size.y, size.z) * (distance || 1.7));
      st.camera.lookAt(centre);
      return centre;
    }
    return { show, frame };
  }

  function chips(items, onPick) {
    const row = document.createElement("div");
    row.className = "chips";
    const buttons = items.map(([value, label]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.addEventListener("click", () => onPick(value));
      row.appendChild(b);
      return [value, b];
    });
    row.select = v => buttons.forEach(([value, b]) => b.setAttribute("aria-pressed", value === v));
    return row;
  }

  function carViewer(root, data) {
    const cars = chips(data.cases.map((c, i) => [i, c.name]), i => { car = i; update(); });
    const fields = chips(Object.entries(FIELDS).map(([k, f]) => [k, f.label]), k => { field = k; update(); });
    const view = document.createElement("div");
    view.className = "canvas";
    const foot = document.createElement("div");
    foot.className = "readout";
    root.append(cars, fields, view, foot);

    const st = stage(view, 35);
    let spinning = !calm, controls = null;
    controls = orbit(st, () => { spinning = false; });
    const scene = carScene(st, data);
    let car = 0, field = "pred_velocity", framed = -1;

    function update() {
      const info = scene.show(car, field);
      if (framed !== car) { controls.target.copy(scene.frame()); framed = car; }
      cars.select(car);
      fields.select(field);
      const [lo, hi] = info.range, c = info.car;
      foot.innerHTML =
        `<div class="bar"><span>${info.field.unit}</span><i style="background:linear-gradient(90deg,${info.stops.join(",")})"></i>` +
        `<span class="ends"><b>${lo.toFixed(0)}</b><b>${hi.toFixed(0)}</b></span></div>` +
        `<dl><div><dt>Drag coefficient</dt><dd>${c.cd_pred} <small>solver ${c.cd_gt}</small></dd></div>` +
        `<div><dt>Pressure error</dt><dd>${c.press_l2} %</dd></div><div><dt>Velocity error</dt><dd>${c.vel_l2} %</dd></div></dl>`;
    }

    st.resize();
    update();
    window.addEventListener("resize", () => st.resize());
    whileVisible(root, () => {
      controls.autoRotate = spinning;
      controls.autoRotateSpeed = 0.9;
      controls.update();
      st.renderer.render(st.scene, st.camera);
    });
  }

  /* ------------------------------------------------------------------ benzene */
  const TAGS = [0x2a78d6, 0xeb6834, 0x1baa8b, 0x8a56c2, 0xd4a017];

  /* molecules: array of molecule indices to draw (all of them if omitted) */
  function benzeneScene(st, md, molecules, detail) {
    const xyz = new Int16Array(buffer(md.xyz)), L = md.box, nMol = md.nAtoms / 12;
    const mols = molecules || Array.from({ length: nMol }, (_, i) => i);
    const bonds = [];                                  // ring C0-C5, then C-H i -> i+6
    for (let i = 0; i < 6; i++) bonds.push([i, (i + 1) % 6], [i, i + 6]);

    const atomGeo = new THREE.SphereGeometry(1, detail, Math.round(detail * 0.75));
    const bondGeo = new THREE.CylinderGeometry(1, 1, 1, 8, 1, true);
    const material = () => new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 });
    const atoms = new THREE.InstancedMesh(atomGeo, material(), mols.length * 12);
    const sticks = new THREE.InstancedMesh(bondGeo, material(), mols.length * bonds.length);

    const tagged = molecules ? mols.slice(0, TAGS.length)      // a few molecules to follow by eye
      : [21, 64, 107, 150, 193];
    const colour = new THREE.Color();
    mols.forEach((m, k) => {
      const t = tagged.indexOf(m);
      for (let a = 0; a < 12; a++) {
        colour.setHex(a >= 6 ? 0xd9d8d3 : t >= 0 ? TAGS[t] : 0x4a4f57);
        atoms.setColorAt(k * 12 + a, colour);
      }
      bonds.forEach((_, b) => sticks.setColorAt(k * bonds.length + b, colour.setHex(t >= 0 ? TAGS[t] : 0x9a9a94)));
    });
    st.scene.add(atoms, sticks);

    const half = L / 2;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(L, L, L)),
      new THREE.LineBasicMaterial({ color: 0xb9b8b3 }));
    edges.visible = !molecules;
    st.scene.add(edges);

    const dummy = new THREE.Object3D(), up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3();
    const p = Array.from({ length: 12 }, () => new THREE.Vector3());

    function setFrame(f) {
      const base = f * md.nAtoms * 3;
      mols.forEach((m, k) => {
        for (let a = 0; a < 12; a++) {
          const o = base + (m * 12 + a) * 3;
          p[a].set(xyz[o] / md.scale - half, xyz[o + 1] / md.scale - half, xyz[o + 2] / md.scale - half);
          dummy.position.copy(p[a]);
          dummy.quaternion.identity();
          dummy.scale.setScalar(a < 6 ? 0.42 : 0.26);
          dummy.updateMatrix();
          atoms.setMatrixAt(k * 12 + a, dummy.matrix);
        }
        bonds.forEach(([i, j], b) => {
          dir.subVectors(p[j], p[i]);
          const len = dir.length();
          dummy.position.addVectors(p[i], p[j]).multiplyScalar(0.5);
          dummy.quaternion.setFromUnitVectors(up, dir.normalize());
          dummy.scale.set(0.11, len, 0.11);
          dummy.updateMatrix();
          sticks.setMatrixAt(k * bonds.length + b, dummy.matrix);
        });
      });
      atoms.instanceMatrix.needsUpdate = true;
      sticks.instanceMatrix.needsUpdate = true;
    }

    /* molecules whose centre is within r of the box centre in the first frame */
    function central(r) {
      const near = [];
      for (let m = 0; m < nMol; m++) {
        let x = 0, y = 0, z = 0;
        for (let a = 0; a < 12; a++) {
          const o = (m * 12 + a) * 3;
          x += xyz[o]; y += xyz[o + 1]; z += xyz[o + 2];
        }
        const d = Math.hypot(x / 12 / md.scale - half, y / 12 / md.scale - half, z / 12 / md.scale - half);
        if (d < r) near.push([d, m]);
      }
      return near.sort((a, b) => a[0] - b[0]).map(e => e[1]);
    }
    return { setFrame, central };
  }

  function mdViewer(root, md) {
    const modes = chips([["all", "Whole box"], ["near", "Close-up"]], setMode);
    const view = document.createElement("div");
    view.className = "canvas";
    const foot = document.createElement("div");
    foot.className = "player";
    foot.innerHTML = `<button type="button">Pause</button><input type="range" min="0" max="${md.nFrames - 1}" value="0" aria-label="Frame"><span></span>`;
    root.append(modes, view, foot);
    const [play, slider, counter] = foot.children;

    const st = stage(view, 32);
    let playing = !calm, scene, frame = 0, last = 0;
    const controls = orbit(st, () => {});

    function setMode(mode) {
      for (let i = st.scene.children.length - 1; i >= 0; i--) {
        const o = st.scene.children[i];
        if (!o.isLight) { st.scene.remove(o); o.geometry.dispose(); o.material.dispose(); }
      }
      const all = benzeneScene(st, md, null, 14);
      if (mode === "near") {
        const ids = all.central(7.5);
        for (let i = st.scene.children.length - 1; i >= 0; i--) {
          const o = st.scene.children[i];
          if (!o.isLight) st.scene.remove(o);
        }
        scene = benzeneScene(st, md, ids, 22);
      } else scene = all;
      const d = mode === "near" ? 38 : 104;
      st.camera.position.set(0.55, 0.38, 0.75).normalize().multiplyScalar(d);
      controls.target.set(0, 0, 0);
      scene.setFrame(frame);
      modes.select(mode);
    }

    function label() {
      slider.value = frame;
      counter.textContent = `frame ${frame + 1} / ${md.nFrames}`;
      play.textContent = playing ? "Pause" : "Play";
    }
    play.addEventListener("click", () => { playing = !playing; label(); });
    slider.addEventListener("input", () => { playing = false; frame = +slider.value; scene.setFrame(frame); label(); });

    st.resize();
    setMode("all");
    label();
    window.addEventListener("resize", () => st.resize());
    whileVisible(root, t => {
      if (playing && t - last > 70) {
        last = t;
        frame = (frame + 1) % md.nFrames;
        scene.setFrame(frame);
        label();
      }
      controls.update();
      st.renderer.render(st.scene, st.camera);
    });
  }

  window.Viewers = { stage, carScene, benzeneScene, carViewer, mdViewer };
})();
