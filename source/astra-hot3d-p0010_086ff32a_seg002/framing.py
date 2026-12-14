from pathlib import Path
import sys

page = Path(sys.argv[1])
marker = "const center = bounds.getCenter(new THREE.Vector3());"
fit = """const point = new THREE.Vector3();
for (const part of Object.values(D.parts)) {
  for (let i = 0; i < part.reference.length; i += 7) {
    bounds.expandByPoint(point.fromArray(part.reference, i));
  }
}
bounds.max.z += .14;
"""
page.write_text(page.read_text().replace(marker, fit+marker))
