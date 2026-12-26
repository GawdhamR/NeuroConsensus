let accessToken: string | null = null
let refreshToken: string | null = null

const encoder = new TextEncoder()
const b64url = (bytes: Uint8Array) => btoa(String.fromCharCode(...bytes)).replace(/\+/g,'-').replace(/\//g,'_').replace(/=+$/,'')
const randomString = (length=48) => {
  const bytes = new Uint8Array(length); crypto.getRandomValues(bytes); return b64url(bytes)
}
const sha256 = async (value:string) => new Uint8Array(await crypto.subtle.digest('SHA-256', encoder.encode(value)))

const config = () => ({
  authorizationEndpoint: import.meta.env.VITE_OIDC_AUTHORIZATION_ENDPOINT as string | undefined,
  tokenEndpoint: import.meta.env.VITE_OIDC_TOKEN_ENDPOINT as string | undefined,
  endSessionEndpoint: import.meta.env.VITE_OIDC_END_SESSION_ENDPOINT as string | undefined,
  clientId: import.meta.env.VITE_OIDC_CLIENT_ID as string | undefined,
  redirectUri: (import.meta.env.VITE_OIDC_REDIRECT_URI as string | undefined) ?? `${location.origin}/`,
  scope: (import.meta.env.VITE_OIDC_SCOPE as string | undefined) ?? 'openid profile email',
  audience: import.meta.env.VITE_OIDC_AUDIENCE as string | undefined,
})

export function oidcConfigured() {
  const c=config(); return Boolean(c.authorizationEndpoint && c.tokenEndpoint && c.clientId)
}

export async function beginLogin() {
  const c=config(); if (!oidcConfigured()) throw new Error('OIDC client is not configured')
  const verifier=randomString(64); const challenge=b64url(await sha256(verifier)); const state=randomString(32)
  sessionStorage.setItem('nc_oidc_verifier',verifier); sessionStorage.setItem('nc_oidc_state',state)
  const q=new URLSearchParams({response_type:'code',client_id:c.clientId!,redirect_uri:c.redirectUri,scope:c.scope,state,code_challenge:challenge,code_challenge_method:'S256'})
  if(c.audience) q.set('audience',c.audience)
  location.assign(`${c.authorizationEndpoint}?${q}`)
}

export async function completeLoginFromUrl(): Promise<boolean> {
  const c=config(); const url=new URL(location.href); const code=url.searchParams.get('code'); const state=url.searchParams.get('state')
  if(!code) return false
  const expected=sessionStorage.getItem('nc_oidc_state'); const verifier=sessionStorage.getItem('nc_oidc_verifier')
  if(!expected || !verifier || state!==expected) throw new Error('OIDC state validation failed')
  const body=new URLSearchParams({grant_type:'authorization_code',client_id:c.clientId!,code,redirect_uri:c.redirectUri,code_verifier:verifier})
  const r=await fetch(c.tokenEndpoint!,{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body})
  if(!r.ok) throw new Error(`OIDC token exchange failed (${r.status})`)
  const token=await r.json(); accessToken=token.access_token ?? null; refreshToken=token.refresh_token ?? null
  sessionStorage.removeItem('nc_oidc_state'); sessionStorage.removeItem('nc_oidc_verifier')
  history.replaceState({},document.title,url.pathname+url.hash)
  return Boolean(accessToken)
}

export async function refreshAccessToken(): Promise<boolean> {
  if(!refreshToken) return false
  const c=config(); const body=new URLSearchParams({grant_type:'refresh_token',client_id:c.clientId!,refresh_token:refreshToken})
  const r=await fetch(c.tokenEndpoint!,{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body})
  if(!r.ok){ accessToken=null; refreshToken=null; return false }
  const token=await r.json(); accessToken=token.access_token ?? null; refreshToken=token.refresh_token ?? refreshToken
  return Boolean(accessToken)
}

export function authHeader(): Record<string,string> { return accessToken ? {Authorization:`Bearer ${accessToken}`} : {} }
export function isAuthenticated(){ return Boolean(accessToken) }
export function logout(){
  const c=config(); accessToken=null; refreshToken=null
  if(c.endSessionEndpoint) location.assign(c.endSessionEndpoint); else location.reload()
}
