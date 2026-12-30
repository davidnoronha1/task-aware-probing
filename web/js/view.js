// three.js view of the live MuJoCo state: primitive geoms from the physics model,
// SO-101 CAD meshes attached to their MuJoCo bodies.
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";

const GEOM_PLANE = 0, GEOM_CYLINDER = 5, GEOM_BOX = 6;

export class View {
  constructor(canvas, model, visual, visualBin) {
    this.model = model;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#101c26");
    this.camera = new THREE.PerspectiveCamera(38, 1, .01, 10);
    // MuJoCo is z-up; everything lives under one rotated root.
    this.root = new THREE.Group();
    this.root.rotation.x = -Math.PI / 2;
    this.scene.add(this.root);
    this.scene.add(new THREE.HemisphereLight("#dfeaf0", "#1d262c", 1.6));
    const sun = new THREE.DirectionalLight("#ffffff", 2.2);
    sun.position.set(.6, 1.2, .7);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -.4, right: .4, top: .4, bottom: -.4, near: .1, far: 3 });
    sun.shadow.bias = -.0004;
    this.scene.add(sun);

    // Camera from scripts/render_demo.py: lookat, distance, azimuth 103°, elevation -18°.
    const look = [.155, 0, .145], dist = .62, az = 103 * Math.PI / 180, el = -18 * Math.PI / 180;
    const fwd = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
    const toThree = (v) => new THREE.Vector3(v[0], v[2], -v[1]);
    this.camera.position.copy(toThree(look.map((l, i) => l - dist * fwd[i])));
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(toThree(look));
    this.controls.enableDamping = true;
    this.controls.update();

    this.bodies = [];
    for (let b = 0; b < model.nbody; b++) {
      const g = new THREE.Group();
      this.root.add(g);
      this.bodies.push(g);
    }
    this.geoms = [];
    for (let i = 0; i < model.ngeom; i++) {
      const type = model.geom_type[i], s = model.geom_size.subarray(3 * i, 3 * i + 3);
      const rgba = model.geom_rgba.subarray(4 * i, 4 * i + 4);
      let geometry;
      if (type === GEOM_PLANE) geometry = new THREE.PlaneGeometry(1.0, 1.0);
      else if (type === GEOM_BOX) geometry = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
      else if (type === GEOM_CYLINDER) geometry = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 48).rotateX(Math.PI / 2);
      else continue;
      const color = new THREE.Color(rgba[0], rgba[1], rgba[2]);
      const material = type === GEOM_PLANE
        ? new THREE.MeshStandardMaterial({ color: "#3a464d", roughness: .95 })
        : new THREE.MeshStandardMaterial({ color, roughness: .55, metalness: .05 });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = type !== GEOM_PLANE;
      mesh.receiveShadow = true;
      mesh.matrixAutoUpdate = false;
      this.root.add(mesh);
      this.geoms.push([i, mesh]);
      if (model.geom("shell").id === i) this.shell = mesh;
    }
    const grid = new THREE.GridHelper(1.0, 20, "#56666e", "#46545b");
    grid.rotation.x = Math.PI / 2;
    grid.position.z = .0005;
    grid.material.transparent = true;
    grid.material.opacity = .35;
    this.root.add(grid);

    for (const part of visual) {
      const pos = new Float32Array(visualBin, part.offset, 3 * part.nvert);
      const idx = new Uint32Array(visualBin, part.offset + 12 * part.nvert, 3 * part.nface);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geometry.setIndex(new THREE.BufferAttribute(idx, 1));
      geometry.computeVertexNormals();
      const [r, g, b] = part.rgba;
      const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
        color: new THREE.Color(r, g, b), roughness: .5, metalness: .1, flatShading: false }));
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.position.set(...part.pos);
      mesh.quaternion.set(part.quat[1], part.quat[2], part.quat[3], part.quat[0]);
      this.bodies[model.body(part.body).id].add(mesh);
    }

    this.marker = new THREE.Mesh(new THREE.RingGeometry(.026, .03, 64),
      new THREE.MeshBasicMaterial({ color: "#66e6a3", transparent: true, opacity: .85, side: THREE.DoubleSide }));
    this.marker.visible = false;
    this.marker.position.z = .0008;
    this.root.add(this.marker);
    this.resize();
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
  }

  resize() {
    const el = this.renderer.domElement.parentElement;
    const w = el.clientWidth, h = el.clientHeight;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // Draw the hidden point weight inside a translucent shell when revealed.
  setHidden(theta, shellMass, reveal, objectBody) {
    if (!this.weight) {
      this.weight = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16),
        new THREE.MeshStandardMaterial({ color: "#f2b35b", roughness: .4 }));
      this.weight.castShadow = true;
    }
    this.bodies[objectBody].add(this.weight);
    const payload = Math.max(theta.mass - shellMass, 1e-4);
    const r = .004 + .012 * Math.cbrt(payload / .42);
    this.weight.scale.setScalar(r);
    const radius = Math.hypot(theta.com_x, theta.com_y), limit = .028 - r;
    const k = radius > limit ? limit / radius : 1;
    this.weight.position.set(theta.com_x * k, theta.com_y * k, 0);
    this.weight.visible = reveal;
    this.shell.material.transparent = reveal;
    this.shell.material.opacity = reveal ? .35 : 1;
    this.shell.material.depthWrite = !reveal;
  }

  showTarget(xy, radius) {
    if (!xy) { this.marker.visible = false; return; }
    this.marker.visible = true;
    this.marker.position.x = xy[0];
    this.marker.position.y = xy[1];
    const s = radius / .03;
    this.marker.scale.set(s, s, 1);
  }

  draw(data) {
    for (let b = 1; b < this.bodies.length; b++) {
      const g = this.bodies[b];
      g.position.set(data.xpos[3 * b], data.xpos[3 * b + 1], data.xpos[3 * b + 2]);
      g.quaternion.set(data.xquat[4 * b + 1], data.xquat[4 * b + 2], data.xquat[4 * b + 3], data.xquat[4 * b]);
    }
    const m4 = new THREE.Matrix4();
    for (const [i, mesh] of this.geoms) {
      const p = data.geom_xpos, R = data.geom_xmat;
      m4.set(R[9 * i], R[9 * i + 1], R[9 * i + 2], p[3 * i],
        R[9 * i + 3], R[9 * i + 4], R[9 * i + 5], p[3 * i + 1],
        R[9 * i + 6], R[9 * i + 7], R[9 * i + 8], p[3 * i + 2], 0, 0, 0, 1);
      mesh.matrix.copy(m4);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
