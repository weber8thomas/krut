// Matière commune : MeshStandardMaterial dont on remplace la couleur, l'ambiance, le soleil et la sortie.
import * as THREE from 'three'
import { COMMON, CONTACT, FOG, SKY } from './glsl'
import type { Library, MatDef } from './library'
import { SHADOW } from './shadows'

/** Uniformes partagés par toutes les matières d'une époque. */
export interface WorldUniforms {
  [k: string]: { value: unknown }
}

/** Uniformes propres à un îlot et à un niveau de détail. */
export interface BlockUniforms {
  tLight: { value: THREE.Texture | null }
  tSun: { value: THREE.Texture | null }
  uLightScale: { value: number }
  uHasSun: { value: number }
  tBati: { value: THREE.Texture | null }
  uFade: { value: number }
}

const VERT_PARS = /* glsl */ `
attribute vec4 color; // racine de la teinte, indice du bâtiment / 255
#ifdef K_LM
  #ifndef USE_UV1
  attribute vec2 uv1;
  #endif
  varying vec2 vLm;
#else
  attribute vec4 color_1; // racine de la lumière / 4
  varying vec4 vLit;
#endif
varying highp vec2 vM;
varying vec3 vTint;
varying highp vec3 vW;
varying vec3 vNw;
flat varying float vBati;
#include <common>
`

const VERT_MAIN = /* glsl */ `
#include <project_vertex>
// glTF compte v vers le bas ; vM compte v vers le haut, comme les normales.
vM = vec2(uv.x, -uv.y);
vTint = color.rgb * color.rgb;
vW = (modelMatrix * vec4(transformed, 1.0)).xyz;
vNw = normalize(mat3(modelMatrix) * objectNormal);
vBati = floor(color.a * 255.0 + 0.5); // plat : jamais mélangé d'un bâtiment à l'autre
#ifdef K_LM
  vLm = uv1;
#else
  vLit = color_1 * color_1 * 4.0;
#endif
`

const FRAG_PARS = /* glsl */ `
${COMMON}
${SKY}
${FOG}
${SHADOW}
${CONTACT}
uniform float uFill;
uniform sampler2D tAlbedo, tNormal, tOrm, tNoise, tBati;
uniform vec4 uMat;   // 1/taille x, 1/taille y, gain, relief
uniform vec4 uMat2;  // libre, libre, temps, translucidité
uniform vec4 uVar;   // variation : clarté, chaleur, rugosité, fréquence
uniform float uFade;
uniform vec3 uSunView, uSunColor, uSunDir;
uniform float uSunNorm, uHasSun;
uniform vec4 uView; // taille de l'image en pixels
uniform vec4 uReading; // calque de certitude, mise au point sur un bâtiment, arbres écartés jusqu'à cette distance, pas de hachure
uniform vec3 uOv[4];
#ifdef K_LM
  uniform sampler2D tLight, tSun;
  uniform float uLightScale;
  varying vec2 vLm;
#else
  varying vec4 vLit;
#endif
#ifdef K_WATER
  const vec3 WATER_BODY = vec3(0.36, 0.40, 0.36);
  uniform sampler2D tMirror;
  uniform float uMirror, uMirrorY;
  uniform mat4 uMirrorMat;
#endif
varying highp vec2 vM;
varying vec3 vTint;
varying highp vec3 vW;
varying vec3 vNw;
flat varying float vBati;

#ifdef K_LM
// Lightmap en B-spline cubique, quatre lectures : pas de losanges sur les ombres douces.
vec3 kBicubic(sampler2D t, vec2 uv) {
  vec2 sz = vec2(textureSize(t, 0));
  vec2 p = uv * sz - 0.5, f = fract(p); p -= f;
  vec2 f2 = f * f, f3 = f2 * f;
  vec2 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0, w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0, w3 = f3 / 6.0, w2 = 1.0 - w0 - w1 - w3;
  vec2 g0 = w0 + w1, g1 = w2 + w3;
  vec2 a = (p + w1 / g0 - 0.5) / sz, b = (p + 1.5 + w3 / g1) / sz;
  return g0.y * (g0.x * texture2D(t, a).rgb + g1.x * texture2D(t, vec2(b.x, a.y)).rgb)
       + g1.y * (g0.x * texture2D(t, vec2(a.x, b.y)).rgb + g1.x * texture2D(t, b).rgb);
}
#endif

vec4 kTex(sampler2D t, vec2 uv, float m) {
#ifdef K_MIX
  // Deuxième lecture tournée et décalée, mêlée par un bruit large : la répétition disparaît.
  vec2 r = vec2(uv.x * 0.8 - uv.y * 0.6, uv.x * 0.6 + uv.y * 0.8) * 0.83 + vec2(0.37, 0.71);
  return mix(texture2D(t, uv), texture2D(t, r), m);
#else
  return texture2D(t, uv);
#endif
}
`

const FRAG_COLOR = /* glsl */ `
if (uFade < 1.0) {
  float kd = kIgn(gl_FragCoord.xy);
  if (uFade >= 0.0 ? kd > uFade : kd < 1.0 + uFade) discard;
}
#ifdef K_BARK
  if (length(vViewPosition) < uReading.z) discard;
#endif
vec2 kUv = vec2(vM.x, -vM.y) * uMat.xy; // la première ligne lue est le haut de l'image
vec3 kN1 = texture2D(tNoise, vM * uVar.w).rgb;
vec3 kN2 = texture2D(tNoise, vM * uVar.w * 5.3 + 0.4).rgb;
float kMix = smoothstep(0.35, 0.65, texture2D(tNoise, vM * 0.11).a);
vec4 kA = kTex(tAlbedo, kUv, kMix);
#ifdef K_WATER
  kA.rgb = mix(texture2D(tAlbedo, kUv, 9.0).rgb, kA.rgb, 0.1); // teinte unie : des taches se liraient comme des algues
#endif
#ifdef K_LEAF
  float kAlpha = kA.a;
  kAlpha = (kAlpha - 0.45) / max(fwidth(kAlpha), 1e-3) + 0.5;
  if (kAlpha <= 0.02 || length(vViewPosition) < uReading.z) discard;
  diffuseColor.a = clamp(kAlpha, 0.0, 1.0);
#endif
vec3 kBase = kA.rgb * uMat.z * vTint;
float kVar = (kN1.r - 0.5) * 2.4 + (kN2.g - 0.5) * 1.1;
kBase *= 1.0 + uVar.x * kVar;
kBase *= 1.0 + uVar.y * 2.4 * vec3(kN1.g - 0.5, 0.0, 0.5 - kN1.g);
vec3 kOrm = kTex(tOrm, kUv, kMix).rgb;
#ifdef K_LEAF
  kBase = mix(vec3(dot(kBase, vec3(0.2126, 0.7152, 0.0722))), kBase, 0.8); // vert de feuille, pas de pelouse synthétique
#endif
diffuseColor.rgb = clamp(kBase, 0.0, 1.0);
`

const FRAG_NORMAL = /* glsl */ `
{
  vec3 kn = kTex(tNormal, kUv, kMix).xyz * 2.0 - 1.0;
  #ifdef K_GLASS
    // Verre à peine ondulé : les reflets ne sont jamais parfaits.
    kn = vec3((texture2D(tNoise, vM * 0.55).rg - 0.5) * 0.035, 1.0);
  #endif
  #ifdef K_WATER
    vec2 kp = vW.xz;
    float kt = uMat2.z;
    vec2 kw = texture2D(tNoise, kp * 0.043 + vec2(kt * 0.011, kt * 0.006)).rg + texture2D(tNoise, kp.yx * 0.11 - vec2(kt * 0.017, kt * 0.009)).ba
            + 0.6 * texture2D(tNoise, kp * 0.31 + vec2(-kt * 0.03, kt * 0.021)).gr - 1.3;
    // Rides fines du courant, visibles de près seulement : au loin elles scintilleraient.
    float kd2 = length(vViewPosition);
    kw += (texture2D(tNoise, kp * 0.93 + vec2(kt * 0.05, -kt * 0.037)).rb - 0.5) * 0.7 * (1.0 - smoothstep(12.0, 60.0, kd2))
        + (texture2D(tNoise, kp.yx * 2.3 - vec2(kt * 0.09, kt * 0.071)).ga - 0.5) * 0.45 * (1.0 - smoothstep(5.0, 24.0, kd2));
    normal = normalize(mat3(viewMatrix) * normalize(vec3(kw.x * 0.11, 1.0, kw.y * 0.11)));
  #else
    vec3 q0 = dFdx(-vViewPosition), q1 = dFdy(-vViewPosition);
    vec2 s0 = dFdx(vM), s1 = dFdy(vM);
    vec3 q1p = cross(q1, normal), q0p = cross(normal, q0);
    vec3 T = q1p * s0.x + q0p * s1.x, B = q1p * s0.y + q0p * s1.y;
    float det = max(dot(T, T), dot(B, B));
    float sc = det == 0.0 ? 0.0 : inversesqrt(det);
    #ifdef K_LEAF
      // La normale vient du houppier, pas de la carte : on ne la retourne pas quand on voit l'envers.
      normal *= faceDirection;
    #endif
    // Normales OpenGL : vert vers v croissant, donc vers le haut.
    normal = normalize(T * (kn.x * uMat.w * sc) + B * (kn.y * uMat.w * sc) + normal * max(kn.z, 0.05));
  #endif
}
`

const FRAG_LIGHT = /* glsl */ `
#ifdef K_GLASS
  // Vitrage devant une pièce sombre.
  material.diffuseColor *= 0.35; material.diffuseContribution *= 0.35;
  material.specularColor = vec3(0.085); material.specularColorBlended = vec3(0.085);
#endif
#ifdef K_WATER
  material.specularColor = vec3(0.022); material.specularColorBlended = vec3(0.022);
  // Une rivière rend peu de lumière par elle-même, 3 à 5 % : c'est le reflet des quais qu'on voit d'abord.
  material.diffuseColor *= WATER_BODY; material.diffuseContribution *= WATER_BODY;
#endif
vec3 geometryPosition = -vViewPosition;
vec3 geometryNormal = normal;
vec3 geometryViewDir = normalize(vViewPosition);
vec3 geometryClearcoatNormal = vec3(0.0);
material.dfg = textureLod(dfgLUT, vec2(material.roughness, saturate(dot(geometryNormal, geometryViewDir))), 0.0).rg;
material.multiScatteringCompensation = 1.0 + material.specularColorBlended * (1.0 / max(material.dfg.x + material.dfg.y, 1e-3) - 1.0);

vec3 kAmb;
#ifdef K_LM
  kAmb = kBicubic(tLight, vLm) * uLightScale;
#else
  kAmb = vLit.rgb;
#endif
// L'œil et l'appareil photo compensent une partie du bleu du ciel à l'ombre.
kAmb = mix(vec3(dot(kAmb, vec3(0.2126, 0.7152, 0.0722))), kAmb, 0.24) * uFill;
float kAo = kContact(vW);
kAmb *= kAo;
#ifndef K_LEAF
  kAmb *= kOrm.r; // creux du relief
#else
  // Une feuille est mate et laisse passer la lumière : presque pas de reflet, et une ombre qui tire vers le vert.
  material.specularColor *= 0.35; material.specularColorBlended *= 0.35; material.specularF90 = 0.12;
  material.roughness = max(material.roughness, 0.62);
  kAmb = max(kAmb, vec3(uSky.z * uFill * 0.16)) * vec3(1.05, 1.08, 0.84); // jamais noire : la lumière passe de feuille en feuille
#endif
#ifdef K_WATER
  kAmb = uHorizon * uSky.z * 0.8;
#endif

IncidentLight directLight;
directLight.direction = uSunView;
directLight.visible = true;
float kNl = dot(normalize(vNw) * (gl_FrontFacing ? 1.0 : -1.0), uSunDir);
float kSun = 0.0;
  if (uHasSun > 0.5) {
    // Petits appareils : soleil précalculé, incidence comprise.
    #ifdef K_LM
      float b = texture2D(tSun, vLm).r * uLightScale;
    #else
      float b = vLit.a;
    #endif
    reflectedLight.directDiffuse += uSunColor * uSunNorm * b * material.diffuseContribution;
  } else
#ifdef K_LEAF
  { kSun = kShadow(vW, vec3(0.0)); }
#else
  if (kNl > 0.0) kSun = kShadow(vW, normalize(vNw) * (gl_FrontFacing ? 1.0 : -1.0)) * smoothstep(0.0, 0.03, kNl);
#endif
directLight.color = uSunColor * kSun;
if (kSun > 0.0) {
  RE_Direct(directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight);
  #ifdef K_LEAF
    // Lumière qui traverse la feuille : jaune-vert, plus vive à contre-jour.
    float kBack = 0.35 + 0.65 * saturate(dot(-geometryNormal, uSunView));
    float kThru = pow(saturate(dot(-geometryViewDir, uSunView)), 5.0);
    reflectedLight.directDiffuse += uSunColor * kSun * (kBack + 0.9 * kThru) * uMat2.w * material.diffuseContribution * vec3(1.18, 1.22, 0.30) / PI;
  #endif
}
vec3 irradiance = kAmb * PI;
// Une surface qui voit peu de ciel ne reflète pas le ciel.
float kOcc = saturate(dot(kAmb, vec3(0.2126, 0.7152, 0.0722)) / max(uSky.z * uFill, 1e-3) * 1.6);
vec3 radiance = vec3(0.0), clearcoatRadiance = vec3(0.0);
#ifdef USE_ENVMAP
  radiance = getIBLRadiance(geometryViewDir, geometryNormal, material.roughness);
  #if !defined(K_GLASS) && !defined(K_WATER)
    radiance *= mix(kOcc, 1.0, 0.1);
  #endif
  #ifdef K_LEAF
    radiance *= 0.12;
  #endif
#endif
#ifdef K_WATER
  if (uMirror > 0.5) {
    vec3 wn = transformDirectionByInverseViewMatrix(normal, viewMatrix);
    vec4 mp = uMirrorMat * vec4(vW.x, uMirrorY, vW.z, 1.0);
    float far = length(vViewPosition);
    // Les rides étirent le reflet vers le spectateur plus que de côté ; quatre lectures en hauteur l'adoucissent.
    vec2 fw = normalize(vW.xz - cameraPosition.xz + 1e-4), sl = wn.xz * (0.16 + 2.6 / (far + 6.0));
    vec2 mu = mp.xy / mp.w * 0.5 + 0.5 + vec2(dot(sl, vec2(-fw.y, fw.x)) * 0.5, dot(sl, fw) * 1.6);
    float st = 0.004 + 0.05 / (far + 4.0), ig = kIgn(gl_FragCoord.xy) - 0.5;
    radiance = vec3(0.0);
    for (int i = 0; i < 4; i++) radiance += 0.25 * texture2D(tMirror, clamp(mu + vec2(0.0, (float(i) - 1.5 + ig) * st), 0.002, 0.998)).rgb;
  }
#endif
`

const FRAG_OUT = /* glsl */ `
#include <opaque_fragment>
vec3 kC = gl_FragColor.rgb;
vec4 kB = texelFetch(tBati, ivec2(int(vBati + 0.5), 0), 0);
if (uReading.y > 0.0 && uRaw < 0.5) {
  float g = dot(kC, vec3(0.2126, 0.7152, 0.0722));
  kC = mix(kC, mix(vec3(g), kC, 0.6) * 0.66, uReading.y * (1.0 - step(0.5, kB.g)));
}
if (uReading.x > 0.0 && uRaw < 0.5) {
  float g = dot(kC, vec3(0.2126, 0.7152, 0.0722));
  int cl = int(kB.r * 255.0 + 0.5);
  vec3 o = mix(vec3(g), kC, 0.25);
  if (cl > 0) {
    // Hachures de graveur : plein, traits, points. La maille suit la distance pour rester lisible.
    float st = exp2(floor(log2(max(length(vViewPosition) * uReading.w, 0.12))));
    vec2 h = vM / st;
    float aa = max(fwidth(h.x + h.y), 1e-4);
    float line = abs(fract(h.x + h.y) - 0.5) * 2.0;
    vec2 dd = fract(h * 1.5) - 0.5;
    float da = max(fwidth(h.x * 1.5) + fwidth(h.y * 1.5), 1e-4);
    float k = cl == 1 ? 1.0 : cl == 2 ? mix(smoothstep(0.42 - aa, 0.42 + aa, line), 0.58, saturate(aa * 1.5)) : mix(1.0 - smoothstep(0.22 - da, 0.22 + da, length(dd)), 0.2, saturate(da));
    o = mix(o, uOv[cl] * (0.15 + 1.25 * g), 0.12 + 0.68 * k);
  }
  kC = mix(kC, o, uReading.x);
}
kC = kFog(kC, cameraPosition, vW);
gl_FragColor = kOutput(kC, diffuseColor.a);
`

function patch(shader: THREE.WebGLProgramParametersWithUniforms) {
  const rep = (s: string, a: string, b: string) => {
    if (!s.includes(a)) throw new Error('Morceau de shader introuvable : ' + a)
    return s.replace(a, b)
  }
  let v = shader.vertexShader
  v = rep(v, '#include <common>', VERT_PARS)
  v = rep(v, '#include <project_vertex>', VERT_MAIN)
  shader.vertexShader = v
  let f = shader.fragmentShader
  f = rep(f, '#include <map_fragment>', FRAG_COLOR)
  f = rep(f, '#include <roughnessmap_fragment>', `#ifdef K_GLASS
  float roughnessFactor = 0.03;
#else
  float roughnessFactor = clamp(roughness * kOrm.g + uVar.z * (kN2.b - 0.5) * 2.0, 0.02, 1.0);
#endif`)
  f = rep(f, '#include <metalnessmap_fragment>', 'float metalnessFactor = metalness * kOrm.b;')
  f = rep(f, '#include <normal_fragment_maps>', FRAG_NORMAL)
  f = rep(f, '#include <lights_fragment_begin>', FRAG_LIGHT)
  f = rep(f, '#include <lights_fragment_maps>', '')
  f = rep(f, '#include <opaque_fragment>', FRAG_OUT)
  for (const c of ['tonemapping_fragment', 'colorspace_fragment', 'fog_fragment', 'dithering_fragment']) f = rep(f, `#include <${c}>`, '')
  f = rep(f, 'void main() {', FRAG_PARS + '\nvoid main() {')
  shader.fragmentShader = f
}

/** Couleurs du calque de certitude : attesté, déduit, supposé. */
export const OVERLAY = ['#000000', '#4fae86', '#e79f26', '#e0593a'] as const

export function makeSurface(def: MatDef, lib: Library, world: WorldUniforms, block: BlockUniforms, lightmapped: boolean) {
  const m = new THREE.MeshStandardMaterial({ roughness: def.roughness, metalness: def.metalness })
  m.name = def.name
  m.side = def.doubleSided ? THREE.DoubleSide : THREE.FrontSide
  const d: Record<string, string> = {}
  if (lightmapped) d.K_LM = ''
  if (def.mix) d.K_MIX = ''
  if (def.kind === 'glass') d.K_GLASS = ''
  if (def.kind === 'water') d.K_WATER = ''
  if (def.name === 'ecorce') d.K_BARK = ''
  if (def.kind === 'leaf') {
    d.K_LEAF = ''
    m.alphaToCoverage = true
    m.transparent = false
  }
  m.defines = { ...m.defines, ...d }
  const maps = lib.maps(def)
  const own = {
    tAlbedo: maps.albedo,
    tNormal: maps.normal,
    tOrm: maps.orm,
    uMat: { value: new THREE.Vector4(1 / def.size[0], 1 / def.size[1], def.gain, def.normal) },
    uMat2: { value: new THREE.Vector4(0, 0, 0, 0.7) },
    // Le bruit a quatre cellules par répétition : sa fréquence découle de la taille voulue.
    uVar: { value: new THREE.Vector4(def.variation[0], def.variation[1], def.variation[2], 1 / (4 * def.variation[3])) },
  }
  if (def.kind === 'water') own.uMat2 = world.uWater as typeof own.uMat2
  const key = 'k' + Object.keys(d).join()
  m.customProgramCacheKey = () => key
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, world, block, own)
    patch(s)
  }
  return m
}
