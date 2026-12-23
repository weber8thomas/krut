// Fonctions GLSL communes aux matières, au ciel et à l'image finale.

export const COMMON = /* glsl */ `
#ifndef PI
#define PI 3.141592653589793
#endif
uniform float uExposure;
uniform float uRaw;
uniform float uFrame;

// Bruit à gradient entrelacé (Jimenez), décalé à chaque image pour être moyenné par l'accumulation.
float kIgn(vec2 p) {
  p += 5.588238 * uFrame;
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// AgX, d'après l'implémentation de Filament reprise par three.js.
vec3 kAgx(vec3 c) {
  const mat3 toRec2020 = mat3(vec3(0.6274, 0.0691, 0.0164), vec3(0.3293, 0.9195, 0.0880), vec3(0.0433, 0.0113, 0.8956));
  const mat3 toSrgb = mat3(vec3(1.6605, -0.1246, -0.0182), vec3(-0.5876, 1.1329, -0.1006), vec3(-0.0728, -0.0083, 1.1187));
  const mat3 inset = mat3(vec3(0.856627153315983, 0.137318972929847, 0.11189821299995),
    vec3(0.0951212405381588, 0.761241990602591, 0.0767994186031903), vec3(0.0482516061458583, 0.101439036467562, 0.811302368396859));
  const mat3 outset = mat3(vec3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
    vec3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294), vec3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
  c = inset * (toRec2020 * c);
  c = clamp((log2(max(c, 1e-10)) + 12.47393) / (4.026069 + 12.47393), 0.0, 1.0);
  vec3 x2 = c * c, x4 = x2 * x2;
  c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
  // Contraste et couleur entre le « Medium High Contrast » et le « Punchy » de Blender.
  float l;
  c = pow(max(c, 0.0), vec3(1.26));
  l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = l + (c - l) * 1.24;
  c = pow(max(outset * c, 0.0), vec3(2.2));
  return clamp(toSrgb * c, 0.0, 1.0);
}

vec3 kSrgb(vec3 c) { return mix(1.055 * pow(max(c, 0.0), vec3(0.41666)) - 0.055, c * 12.92, vec3(lessThanEqual(c, vec3(0.0031308)))); }

// Sortie : valeurs d'affichage (l'anticrénelage matériel se résout alors correctement), ou linéaires
// quand on filme pour un reflet.
vec4 kOutput(vec3 c, float a) {
  if (uRaw > 0.5) return vec4(min(c, vec3(64.0)), a);
  c = kSrgb(kAgx(c * uExposure));
  return vec4(c + (kIgn(gl_FragCoord.xy) - 0.5) / 255.0, a);
}
`

export const SKY = /* glsl */ `
uniform sampler2D tSky;
uniform vec4 uSky; // azimut du soleil (tours), position du soleil dans l'image, intensité, présence
uniform vec3 uHorizon;

vec3 kSky(vec3 d) {
  float az = atan(d.x, -d.z) / (2.0 * PI);
  float el = asin(clamp(d.y, -1.0, 1.0)) / (0.5 * PI);
  vec2 uv = vec2(fract(az - uSky.x + uSky.y), clamp(el, 0.0015, 0.9995));
  vec3 c = pow(textureLod(tSky, uv, 0.0).rgb, vec3(2.4)) * 8.0;
  c = mix(uHorizon, c, uSky.w);
  // Sous l'horizon, la brume.
  return mix(uHorizon, c, smoothstep(-0.02, 0.05, d.y)) * uSky.z;
}
`

export const FOG = /* glsl */ `
uniform vec2 uHaze; // densité par mètre, hauteur caractéristique
vec3 kFog(vec3 c, vec3 cam, vec3 w) {
  vec3 v = w - cam;
  float d = length(v);
  float h = uHaze.y;
  // Intégrale d'une densité exp(-y/h) le long du rayon.
  float dy = v.y / h;
  float t = exp(-max(cam.y, 0.0) / h) * (abs(dy) > 1e-3 ? (1.0 - exp(-dy)) / dy : 1.0);
  float f = 1.0 - exp(-d * uHaze.x * t);
  return mix(c, uHorizon * uSky.z, clamp(f, 0.0, 1.0));
}
`
