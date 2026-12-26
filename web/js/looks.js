// Compositions of the exploded view. Same data, same points; only places, camera and colors differ.
// Units: 1 = the picture's height. z runs towards the viewer. half = half the height the camera sees.
const LIGHT = { groundA: "#F7F8F4", groundB: "#DDE3DA", ink: "#172825", gaze: "#D2621E", move: "#D2621E", leader: "#6F908A", plate: "#FBFCF9", plateShade: "#D3DCD4", hole: "#EEF0EA", paper: "#FFFFFF", shade: "#A9B8B0", contour: "#224A44" };
const DARK = { groundA: "#1D332E", groundB: "#0D1715", warm: "#702B1B", ink: "#F2F4EE", gaze: "#EC8A46", move: "#EC8A46", leader: "#6F908A", plate: "#26423C", plateShade: "#14221F", hole: "#0D1715", paper: "#F2F4EE", shade: "#3C5A53", contour: "#172825" };

const words = (dy, extra = {}) => [["pic", "Picture"], ["cut", "Person"], ["p68", "Landmarks"], ["mesh", "Wireframe"], ["head", "Surface"], ["eyes", "Gaze"], ["num", "128 numbers"]].map(([of, text]) => ({ of, text, dx: 0, dy, ...(extra[of] || {}) }));

export const LOOKS = {
  // A. bench: an engineering drawing in daylight. Picture, person, landmarks, wireframe, surface: five layers, evenly spaced
  bench: {
    color: LIGHT, anchor: [0, 0], light: [0.5, -0.55], shadow: 0.30, hole: 1,
    on: { eyes: 0, gaze: 0, num: 0 }, solid: true, plate: true, ball: 0.4, ray: 0.24,
    layers: { cut: { z: 0.50 }, out: { z: 0.50 }, p68: { z: 1.12, x: 0.31, s: 1.06, relief: 0 }, mesh: { z: 1.70, x: 0.55, s: 1.06 }, head: { z: 2.26, x: 0.74, s: 1.06 }, eyes: { z: 2.26, x: 0.62, s: 1.06 }, num: { z: 2.28 } },
    style: { out: { w: 2.6 }, p68: { string: 1, w: 3, mark: 8.5 }, mesh: { w: 1.2, alpha: 0.85, dot: 2.8, stag: 0.28, arc: 0.4 }, head: { w: 1.1, alpha: 0.8, flight: 1, stag: 0.10, arc: 0 }, num: { w: 0 } },
    num: { w: 0.84, h: 0.84, em: 0.046 }, cam: { yaw: -37, pitch: 9, fov: 22, half: 0.78, x: 0.42, y: -0.11, z: 1.36, lens: 0.008 }, leader: 0, leaderW: 1.3, leaderSeq: ["pic", "cut", "p68", "mesh", "head"],
    floor: { y: -0.62, items: [["pic", 2.0, 0.5, 0.34], ["cut", 1.1, 0.4, 0.22], ["p68", 0.6, 0.3, 0.22], ["mesh", 0.66, 0.5, 0.26], ["head", 0.7, 0.55, 0.34], ["eyes", 0.5, 0.3, 0.26]] },
  },
  // B. the same row in the dark
  shells: {
    color: DARK, anchor: [0, 0], light: [0.5, -0.4], shadow: 0.4, hole: 1,
    on: { eyes: 0, gaze: 0, num: 0 }, solid: true, plate: true, ball: 0.4, ray: 0.24,
    layers: { cut: { z: 0.50 }, out: { z: 0.50 }, p68: { z: 1.12, x: 0.31, s: 1.06, relief: 0 }, mesh: { z: 1.70, x: 0.55, s: 1.06 }, head: { z: 2.26, x: 0.74, s: 1.06 }, eyes: { z: 2.26, x: 0.62, s: 1.06 }, num: { z: 2.28 } },
    style: { out: { w: 2.6 }, p68: { string: 1, w: 3, mark: 8.5 }, mesh: { w: 1.2, alpha: 0.85, dot: 2.8, stag: 0.28, arc: 0.4 }, head: { w: 1.1, alpha: 0.8, flight: 1, stag: 0.10, arc: 0 }, num: { w: 0 } },
    num: { w: 0.84, h: 0.84, em: 0.046 }, cam: { yaw: -37, pitch: 9, fov: 22, half: 0.78, x: 0.42, y: -0.11, z: 1.36, lens: 0.008 }, leader: 0, leaderW: 1.3, leaderSeq: ["pic", "cut", "p68", "mesh", "head"],
  },
};
// C. all in the row at once: expression on the surface and, in front of it, his eyes. For a square picture on a 16:9 page.
const ROW = { ...LOOKS.bench, six: true, ray: 0.2, layers: { ...LOOKS.bench.layers, cut: { z: 0.46 }, out: { z: 0.46 }, p68: { z: 1.02, x: 0.26, s: 1.06, relief: 0 }, mesh: { z: 1.56, x: 0.54, s: 1.06 }, head: { z: 2.10, x: 0.75, s: 1.06 }, eyes: { z: 2.56, x: 0.86, s: 1.06 } } };
LOOKS.wide = { ...ROW, layers: { ...ROW.layers, p68: { ...ROW.layers.p68, x: 0.32 }, mesh: { ...ROW.layers.mesh, x: 0.63 }, head: { ...ROW.layers.head, x: 0.85 }, eyes: { ...ROW.layers.eyes, x: 0.95 } }, cam: { ...ROW.cam, yaw: -36, pitch: 8, half: 0.87, x: 0.58, y: -0.10, z: 1.44 } };
for (const k of ["bench", "shells", "wide"]) { LOOKS[k].labels = words(-0.555, { num: { dy: k === "shells" ? 0.38 : 0.34 }, pic: { dx: -0.27, dy: 0.525 } }); LOOKS[k].labelEm = 0.074; }
// the wide film: a wide open mouth reaches further down, so the words and the shadows under them stand a little lower
LOOKS.wide.labels = words(-0.6, { pic: { dx: -0.27, dy: 0.525 }, cut: { dy: -0.585 } }); LOOKS.wide.floor = { ...LOOKS.wide.floor, y: -0.665 };
// upright, 4:5: the same six in two rows. Picture, person, landmarks above; wireframe, surface, eyes below
LOOKS.tall = { ...LOOKS.wide, second: 0.142, layers: { ...ROW.layers, mesh: { z: 0.46, x: -0.25, y: -1.1, s: 1.06 }, head: { z: 1.04, x: 0.0, y: -1.1, s: 1.06 }, eyes: { z: 1.52, x: 0.14, y: -1.1, s: 1.06 } } };
