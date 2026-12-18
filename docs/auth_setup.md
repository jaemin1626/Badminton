# Smash Score 로그인 설정

현재 로그인은 **Google OAuth**를 사용하고, 새 계정은 관리자가 승인한 뒤 사용할 수 있다. 비밀번호는 앱에서 저장하지 않는다. 모든 계정과 세션은 이 PC의 `data/accounts.sqlite3`에 저장된다.

## 1. HTTPS 주소와 OAuth 앱 준비

외부 PC·휴대폰에서 쓰려면 먼저 이 PC의 FastAPI 서버에 도달하는 HTTPS 주소가 필요하다. 개인용 Tailscale Serve를 쓸 경우 PC와 휴대폰을 같은 Tailnet에 연결하고, 서버 실행 후 `tailscale serve localhost:8000`을 실행해 HTTPS 주소를 확인한다.

Google Cloud Console에서 OAuth 클라이언트 유형을 웹 애플리케이션으로 만들고, 승인된 리디렉션 URI에 아래 주소를 등록한다.

```text
https://<이 PC의 HTTPS 주소>/auth/callback/google
```

Google OAuth 동의 화면에서 앱을 테스트 상태로 두면 지정된 테스트 사용자만 로그인할 수 있다. 일반 사용자에게 공개하기 전에는 Google의 앱 검증·동의 화면 요구사항을 확인한다.

## 2. 서버 설정 파일

저장소 루트의 `data` 폴더에 `auth.env` 파일을 만든다. `data/`는 `.gitignore` 대상이므로 이 파일을 저장소에 커밋하지 않는다.

```dotenv
SMASH_SCORE_PUBLIC_URL=https://<이 PC의 HTTPS 주소>
SMASH_SCORE_ADMIN_EMAIL=관리자에게_사용할_검증된_이메일
GOOGLE_CLIENT_ID=Google_웹_클라이언트_ID
GOOGLE_CLIENT_SECRET=Google_웹_클라이언트_보안키
```

이 파일과 OAuth 보안키를 GitHub·메신저·스크린샷에 올리지 않는다. `SMASH_SCORE_PUBLIC_URL`은 실제로 휴대폰에서 접속할 HTTPS 주소와 정확히 일치해야 한다. 값을 저장한 뒤 서버를 재시작한다.

## 3. 첫 로그인과 가입 승인

1. `SMASH_SCORE_ADMIN_EMAIL`과 일치하는 **검증된 이메일**로 Google 로그인을 처음 하면 첫 관리자 계정이 만들어진다.
2. 다른 사용자의 첫 로그인은 `승인 대기` 상태로 등록되고, 영상 업로드·조회 API는 사용할 수 없다.
3. 관리자는 앱의 `회원 관리` 버튼 또는 `/admin`에서 신청자를 승인·거절하고, 기존 회원을 정지·복구한다.
4. 활성 회원은 본인이 올린 영상만 볼 수 있다. 관리자는 기존 로컬 영상과 모든 회원 영상을 관리할 수 있다.

로그인 상태는 `HttpOnly`, `SameSite=Lax` 쿠키와 서버 측 만료 세션으로 관리한다. OAuth 상태값을 확인하고, 브라우저의 변경 요청은 같은 출처에서만 허용한다. 서비스 워커는 정적 UI 파일만 캐시하며 로그인 정보·API 응답·영상은 저장하지 않는다.

> **접근 제한 안내:** Tailscale Serve 주소는 Tailnet에 가입한 기기만 접근할 수 있지만, OAuth 로그인도 계속 적용된다. Cloudflare Tunnel 등으로 일반 인터넷에 공개하기 전에는 OAuth 공급자 설정, HTTPS, 관리자 이메일, 승인 흐름을 확인한다. OAuth 보안키가 없거나 잘못 설정되면 로그인은 실패하도록 동작한다.
