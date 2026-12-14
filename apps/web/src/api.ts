export const RECONNECT_MESSAGE = '로컬 서버와 연결이 잠시 끊겼습니다. 자동으로 다시 연결합니다. 실행파일이 종료됐다면 AuroraVoiceLab.exe를 실행해 주세요.';
const DELIVERY_MESSAGE = '서버 응답을 받지 못했습니다. 중복 실행을 막기 위해 요청을 자동 재전송하지 않았습니다. 연결 복구 후 작업 내역에서 접수 여부를 확인해 주세요.';

export class NetworkRequestError extends Error {
  readonly uncertain: boolean;
  constructor(uncertain: boolean) {
    super(uncertain ? DELIVERY_MESSAGE : RECONNECT_MESSAGE);
    this.name = 'NetworkRequestError';
    this.uncertain = uncertain;
  }
}

export function isTransientNetworkError(value: unknown): boolean {
  if(value instanceof NetworkRequestError) return !value.uncertain;
  const message = value instanceof Error ? value.message : String(value);
  return message.includes(RECONNECT_MESSAGE) || [
    'TypeError: Failed to fetch', 'Failed to fetch',
    'TypeError: NetworkError when attempting to fetch resource.',
  ].includes(message);
}

type Options = {
  getToken: () => string;
  onNetworkError?: (error: NetworkRequestError) => void;
  fetcher?: typeof fetch;
  readTimeoutMs?: number;
  writeTimeoutMs?: number;
};

export function createApiClient(config: Options) {
  return async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
    const method = (options.method || 'GET').toUpperCase();
    const mutating = !['GET', 'HEAD'].includes(method);
    const headers = new Headers(options.headers);
    if(mutating) headers.set('X-Aurora-Token', config.getToken());
    if(options.body && !(options.body instanceof FormData)) headers.set('Content-Type', 'application/json');
    const controller = new AbortController();
    const abort = () => controller.abort();
    if(options.signal?.aborted) {
      throw new DOMException('Request cancelled', 'AbortError');
    }
    options.signal?.addEventListener('abort', abort, {once: true});
    const timeout = setTimeout(abort, mutating ? config.writeTimeoutMs ?? 120000 : config.readTimeoutMs ?? 20000);
    let response: Response;
    let body: string;
    try {
      response = await (config.fetcher || fetch)('/api' + path, {...options, method, headers, signal: controller.signal});
      body = await response.text();
    } catch(error) {
      if(options.signal?.aborted) throw error;
      const failure = new NetworkRequestError(mutating);
      config.onNetworkError?.(failure);
      throw failure;
    } finally {
      clearTimeout(timeout);
      options.signal?.removeEventListener('abort', abort);
    }
    let data: any;
    try {data = body ? JSON.parse(body) : null;}
    catch {throw new Error(`서버 응답을 읽을 수 없습니다 (HTTP ${response.status}). 잠시 후 다시 확인해 주세요.`);}
    if(!response.ok) {
      const detail = data?.detail;
      const message = typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map(item =>
        `${item.field || item.loc?.join('.') || '입력'}: ${item.message || item.msg || '값을 확인해 주세요.'}`).join(', ') : '';
      throw new Error(message || `요청을 처리하지 못했습니다 (HTTP ${response.status}).`);
    }
    return data as T;
  };
}
