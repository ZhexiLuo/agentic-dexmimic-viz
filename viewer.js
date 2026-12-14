// Adapted from DexRetargetBench to load shared meshes and one recording per case.
const {THREE, CameraControls} = window.ReplayRuntime;
CameraControls.install({THREE});
const caseId = new URLSearchParams(location.search).get('case');
const [D, handGeometry] = await Promise.all([caseId, 'sharpa'].map(async name => {
  const response = await fetch(`data/${encodeURIComponent(name)}.json`);
  return response.json();
}));
D.geometry.push(...handGeometry);
D.hands = await fetch(`data/hands-${D.task_id}.json`).then(response => response.json());
const $ = id => document.getElementById(id);

function decode(text, Type = Float32Array) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Type(bytes.buffer);
}

const renderer = new THREE.WebGLRenderer({canvas: $('view'), antialias: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
const scene = new THREE.Scene();
scene.background = new THREE.Color('#101722');
scene.add(new THREE.HemisphereLight(0xdceaff, 0x586676, 2.4));
for (const position of [[1, -2, 4], [-2, 1, 2]]) {
  const light = new THREE.DirectionalLight(0xffffff, 1.8);
  light.position.set(...position);
  scene.add(light);
}
const camera = new THREE.PerspectiveCamera(40, 1, .002, 100);
camera.up.set(0, 0, 1);
camera.position.set(.6, -.8, .5);
const controls = new CameraControls(camera, renderer.domElement);
controls.mouseButtons.left = CameraControls.ACTION.ROTATE;
controls.mouseButtons.right = CameraControls.ACTION.TRUCK;
controls.mouseButtons.wheel = CameraControls.ACTION.DOLLY;
controls.minPolarAngle = .01;
controls.maxPolarAngle = Math.PI - .01;
controls.minDistance = .01;
controls.dollySpeed = .3;
controls.smoothTime = .05;
controls.draggingSmoothTime = 0;

const groups = {};
for (const name of ['robot', 'objects', 'reference', 'reference-objects', 'reference-hands']) {
  groups[name] = new THREE.Group();
  (name.startsWith('reference-') ? groups.reference : scene).add(groups[name]);
}
const geometry = D.geometry.map(record => {
  const mesh = new THREE.BufferGeometry();
  mesh.setAttribute('position', new THREE.BufferAttribute(decode(record.vertices), 3));
  mesh.setIndex(new THREE.BufferAttribute(decode(record.faces, Uint32Array), 1));
  mesh.computeVertexNormals();
  return mesh;
});

function pose(object, values, offset = 0) {
  object.position.fromArray(values, offset);
  object.quaternion.set(values[offset + 4], values[offset + 5], values[offset + 6], values[offset + 3]);
}

const actualBodies = new Map(), referenceBodies = new Map();
const bodyPoses = decode(D.body_poses);
for (const record of D.meshes) {
  let parent;
  if (record.part !== null) {
    if (!actualBodies.has(record.part)) {
      const actual = new THREE.Group(), reference = new THREE.Group();
      groups.objects.add(actual);
      groups['reference-objects'].add(reference);
      actualBodies.set(record.part, actual);
      referenceBodies.set(record.part, reference);
    }
    parent = actualBodies.get(record.part);
  } else if (record.robot) {
    if (!actualBodies.has(record.body)) {
      const body = new THREE.Group();
      groups.robot.add(body);
      actualBodies.set(record.body, body);
    }
    parent = actualBodies.get(record.body);
  } else {
    parent = new THREE.Group();
    scene.add(parent);
    pose(parent, bodyPoses, record.body * 7);
  }
  const material = new THREE.MeshStandardMaterial({
    color: new THREE.Color(...record.color), roughness: .6, metalness: .1, side: THREE.DoubleSide
  });
  const mesh = new THREE.Mesh(geometry[record.geometry], material);
  pose(mesh, [...record.position, ...record.quaternion]);
  parent.add(mesh);
  if (record.part !== null) {
    const ghost = new THREE.Mesh(mesh.geometry, new THREE.MeshStandardMaterial({
      color: 0x54e2b4, transparent: true, opacity: .28, depthWrite: false, side: THREE.DoubleSide
    }));
    ghost.position.copy(mesh.position);
    ghost.quaternion.copy(mesh.quaternion);
    referenceBodies.get(record.part).add(ghost);
  }
}
for (const part of Object.values(D.parts)) {
  part.actual = decode(part.actual);
  part.reference = decode(part.reference);
}
const handMeshes = Object.values(D.hands).map(record => {
  const vertices = decode(record.vertices);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vertices.length / D.reference_time.length), 3));
  geometry.setIndex(new THREE.BufferAttribute(decode(record.faces, Uint32Array), 1));
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    color: 0x78aaf0, transparent: true, opacity: .28, depthWrite: false, side: THREE.DoubleSide
  }));
  mesh.frustumCulled = false;
  groups['reference-hands'].add(mesh);
  return {vertices, mesh};
});
const rows = new Map();
for (const name of Object.keys(D.parts)) {
  const row = $('metrics').insertRow();
  row.insertCell().textContent = name;
  rows.set(name, [row.insertCell(), row.insertCell()]);
}
const handRows = new Map();
for (const side of Object.keys(D.hand_tracking)) {
  const row = $('hand-metrics').insertRow();
  row.insertCell().textContent = side;
  handRows.set(side, [row.insertCell(), row.insertCell()]);
}
$('hand-note').textContent = handRows.size
  ? `Mean world-space distances using the benchmark correspondence. Limits: ${D.hand_thresholds_cm.hand_keypoint} cm / ${D.hand_thresholds_cm.fingertip} cm.`
  : 'Hand tracking unavailable: no benchmark keypoint correspondence for this hand model.';
const hasPhysical = D.time.length > 0;
for (const name of ['robot', 'objects']) {
  $(name).disabled = !hasPhysical;
  $(name).checked = hasPhysical;
  groups[name].visible = hasPhysical;
}
for (const name of Object.keys(groups)) {
  $(name).onchange = () => {
    groups[name].visible = $(name).checked;
    if (name === 'reference') {
      for (const child of ['reference-objects', 'reference-hands']) $(child).disabled = !$(name).checked;
    }
  };
}

function previousFrame(times, time) {
  let left = 0, right = times.length;
  while (left + 1 < right) {
    const middle = (left + right) >> 1;
    if (times[middle] <= time) left = middle;
    else right = middle;
  }
  return left;
}

const nextPosition = new THREE.Vector3(), nextQuaternion = new THREE.Quaternion();
function referencePose(object, values, left, right, alpha) {
  pose(object, values, left * 7);
  nextPosition.fromArray(values, right * 7);
  nextQuaternion.set(values[right * 7 + 4], values[right * 7 + 5], values[right * 7 + 6], values[right * 7 + 3]);
  object.position.lerp(nextPosition, alpha);
  object.quaternion.slerp(nextQuaternion, alpha);
}

let time = 0, playing = true, previous = performance.now();
$('timeline').max = D.duration;
$('profile').textContent = `${D.profile} · seed ${D.seed}`;
$('identity').textContent = `Task ${D.task_id} · ${D.source}`;
const recordedEnd = hasPhysical ? D.time.at(-1) : 0;
$('coverage').textContent = `Recorded coverage: ${recordedEnd.toFixed(2)} / ${D.duration.toFixed(2)} s · ${D.time.length} physical frames.`;

function displayMetrics(frame, held) {
  for (const [name, cells] of rows) {
    const part = D.parts[name];
    cells[0].textContent = hasPhysical && !held ? `${part.position_error_cm[frame].toFixed(2)} cm` : '—';
    cells[1].textContent = hasPhysical && !held ? `${part.orientation_error_deg[frame].toFixed(2)}°` : '—';
  }
  for (const [side, cells] of handRows) {
    const hand = D.hand_tracking[side];
    cells[0].textContent = hasPhysical && !held ? `${hand.hand_keypoint_error_cm[frame].toFixed(2)} cm` : '—';
    cells[1].textContent = hasPhysical && !held ? `${hand.fingertip_error_cm[frame].toFixed(2)} cm` : '—';
  }
}

function display() {
  const frame = previousFrame(D.time, time);
  const held = hasPhysical && time > recordedEnd + 1e-9;
  const referenceTime = hasPhysical && !held ? D.time[frame] : time;
  const left = previousFrame(D.reference_time, referenceTime), right = Math.min(left + 1, D.reference_time.length - 1);
  const alpha = left === right ? 0 : (referenceTime - D.reference_time[left]) / (D.reference_time[right] - D.reference_time[left]);
  if (hasPhysical) {
    for (const [key, object] of actualBodies) {
      if (typeof key === 'number') pose(object, bodyPoses, (frame * D.body_count + key) * 7);
      else pose(object, D.parts[key].actual, frame * 7);
    }
  }
  for (const [name, object] of referenceBodies) referencePose(object, D.parts[name].reference, left, right, alpha);
  for (const hand of handMeshes) {
    const position = hand.mesh.geometry.attributes.position;
    const stride = position.array.length;
    for (let index = 0; index < stride; index++) {
      const a = hand.vertices[left * stride + index];
      const b = hand.vertices[right * stride + index];
      position.array[index] = a + (b - a) * alpha;
    }
    position.needsUpdate = true;
    hand.mesh.geometry.computeVertexNormals();
  }
  displayMetrics(frame, held);
  $('frame').textContent = hasPhysical && !held ? `@ ${D.time[frame].toFixed(3)} s` : 'No physical sample';
  $('status').textContent = !hasPhysical ? 'No physical frames. Showing demonstration only.'
    : held ? `Recording ended at ${recordedEnd.toFixed(2)} s; actual state is held. Reference continues.`
    : `Recorded physics · ${D.result?.reason || 'unfinished recording'}`;
  $('clock').textContent = `${time.toFixed(2)} / ${D.duration.toFixed(2)} s`;
  $('timeline').value = time;
}

function resize() {
  const {clientWidth: width, clientHeight: height} = $('viewport');
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe($('viewport'));
resize();
display();
scene.updateMatrixWorld(true);
const bounds = new THREE.Box3().setFromObject(groups['reference-objects']);
if (hasPhysical) bounds.expandByObject(groups.robot).expandByObject(groups.objects);
const center = bounds.getCenter(new THREE.Vector3());
const radius = bounds.getSize(new THREE.Vector3()).length() / 2;
function resetView() {
  const distance = Math.max(.2, controls.getDistanceToFitSphere(radius));
  const eye = center.clone().addScaledVector(new THREE.Vector3(.6, -.8, .5).normalize(), distance * 1.15);
  controls.setLookAt(...eye.toArray(), ...center.toArray(), false);
}
resetView();
$('reset').onclick = resetView;
$('play').onclick = () => { playing = !playing; $('play').textContent = playing ? 'Pause' : 'Play'; };
$('start').onclick = () => { time = 0; display(); };
$('timeline').oninput = () => { time = Number($('timeline').value); display(); };
renderer.domElement.addEventListener('contextmenu', event => event.preventDefault());

function animate(now) {
  requestAnimationFrame(animate);
  const delta = (now - previous) / 1000;
  previous = now;
  if (playing) {
    time += delta * Number($('speed').value);
    if (time > D.duration) time = 0;
    display();
  }
  controls.update(delta);
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);
