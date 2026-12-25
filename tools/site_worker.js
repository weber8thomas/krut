// Sert le site rangé dans R2. Non référencé : chaque réponse demande aux moteurs de recherche de l'ignorer.
export default {
  async fetch(request, env) {
    if (request.method !== 'GET' && request.method !== 'HEAD') return new Response('Méthode refusée', { status: 405 });
    let key;
    try {
      key = decodeURIComponent(new URL(request.url).pathname).slice(1) || 'index.html';
    } catch {
      return new Response('Adresse invalide', { status: 400 });
    }
    const headers = new Headers({
      'X-Robots-Tag': 'noindex, nofollow',
      'Referrer-Policy': 'no-referrer-when-downgrade',
      'X-Content-Type-Options': 'nosniff',
    });
    const range = request.headers.has('range');
    let o;
    try {
      o = await env.SITE.get(key, { onlyIf: request.headers, ...(range ? { range: request.headers } : {}) });
    } catch {
      return new Response('Plage invalide', { status: 416, headers });
    }
    if (!o) return new Response('Introuvable', { status: 404, headers });
    o.writeHttpMetadata(headers);
    headers.set('ETag', o.httpEtag);
    headers.set('Accept-Ranges', 'bytes');
    // Vite met une empreinte dans le nom des fichiers de assets/ ; les autres gardent leur nom d'une version à l'autre
    headers.set('Cache-Control', key.startsWith('assets/') ? 'public, max-age=31536000, immutable' : /\.(html|json)$/.test(key) ? 'no-cache' : 'public, max-age=600');
    if (!('body' in o)) return new Response(null, { status: 304, headers });
    let status = 200;
    if (range && o.range) {
      const start = o.range.offset ?? o.size - o.range.suffix;
      const length = o.range.length ?? o.size - start;
      headers.set('Content-Range', `bytes ${start}-${start + length - 1}/${o.size}`);
      status = 206;
    }
    return new Response(request.method === 'HEAD' ? null : o.body, { status, headers });
  },
};
