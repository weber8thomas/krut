// TSL sans ses types : ils suivent mal les expressions longues et ralentissent la vérification.
import * as T from 'three/tsl'
/* eslint-disable @typescript-eslint/no-explicit-any */
export type N = any
export const tsl = T as any
