"""Set an object-centered orbit target on the official single-file replay."""

import sys
from pathlib import Path

page = Path(sys.argv[1])
html = page.read_text()
start = html.index("function display() {")
html = (
    html[:start]
    + """const focus = new THREE.Vector3();
const shift = new THREE.Vector3();
const eye = new THREE.Vector3();
let viewScale = 1;
function followGlasses() {
  const target = actualBodies.get('target').position;
  const t = THREE.MathUtils.smoothstep(time, 1.05, 1.95);
  const scale = 1 - .48 * t;
  shift.copy(target).sub(focus);
  focus.copy(target);
  controls.getTarget(eye).add(shift);
  controls.moveTo(...eye.toArray(), false);
  if (scale !== viewScale) controls.dollyTo(controls.distance * scale / viewScale, false);
  viewScale = scale;
}
"""
    + html[start:]
)
html = html.replace(
    "  displayMetrics(frame, held);",
    "  followGlasses();\n  displayMetrics(frame, held);",
)
start = html.index("const bounds = new THREE.Box3().setFromObject")
end = html.index("resetView();", start)
html = (
    html[:start]
    + """function resetView() {
  const distance = 1.85 * viewScale / Math.min(camera.aspect, 1);
  const direction = new THREE.Vector3(.6, -.8, .5).normalize();
  eye.copy(focus).addScaledVector(direction, distance);
  controls.setLookAt(...eye.toArray(), ...focus.toArray(), false);
}
"""
    + html[end:]
)
page.write_text(html)
