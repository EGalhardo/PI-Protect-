# Protect IP — assistente IA no servidor

O chatbot mantém o endpoint FastAPI `/api/chat`, a recuperação dos documentos do IAPI/SENADIAC e o formato actual de resposta.

O modelo principal é o Grok, servido pela API Groq (chave `GROQ_API_KEY`, modelo `openai/gpt-oss-120b` por omissão). Se o Grok atingir o limite ou ficar indisponível, o backend usa modelos gratuitos da OpenRouter (`OPENROUTER_API_KEY`). A integração Codex e a ligação directa à OpenAI foram removidas.

Nota sobre limites: o plano gratuito da Groq tem 8.000 tokens por minuto para estes modelos. Por isso o histórico enviado ao Grok é limitado (`GROQ_HISTORY_CHARS`, 2.000 caracteres por omissão); a pergunta actual e os excertos oficiais seguem sempre inteiros.

## Acção de segurança imediata

As chaves que foram coladas na conversa devem ser consideradas **expostas**. Revoga-as no painel de cada serviço e cria chaves novas. Não vou reutilizar nem copiar os valores expostos. Só introduzas as novas chaves no gestor de segredos do servidor, depois de as revogares.

## Configuração no servidor

Define as variáveis no alojamento do backend (ou num `.env` local que não seja versionado):

```env
GROQ_API_KEY=<chave Groq (Grok), guardada apenas no servidor>
GROQ_MODEL=openai/gpt-oss-120b
GROQ_API_URL=https://api.groq.com/openai/v1/chat/completions
GROQ_HISTORY_CHARS=2000
OPENROUTER_API_KEY=<chave OpenRouter, guardada apenas no servidor>
OPENROUTER_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
OPENROUTER_FALLBACK_MODEL=google/gemma-4-26b-a4b-it:free
OPENROUTER_API_URL=https://openrouter.ai/api/v1/responses
OPENROUTER_HTTP_REFERER=
PROVIDER_CIRCUIT_SECONDS=120
PI_MAX_MESSAGE_CHARS=4000
PI_MAX_HISTORY_CHARS=24000
PI_MAX_OUTPUT_TOKENS=900
```

`.env.example` contém apenas nomes e valores predefinidos não secretos. `.gitignore` ignora `.env` e variantes, mantendo `.env.example`. Não existe ficheiro `.env` com credenciais neste workspace. As chaves não são expostas ao browser; `/api/status` devolve apenas indicadores booleanos de configuração.

## Protecções e limites

- Um circuit breaker em memória por fornecedor/modelo suspende temporariamente chamadas após HTTP 429. Se o Grok estiver limitado, a chamada segue para o OpenRouter gratuito.
- O histórico é validado e limitado antes de ser enviado; mensagens inválidas são descartadas e contexto antigo é removido primeiro.
- A lista de conversas guarda apenas identificador, título curto e data em `sessionStorage` no separador actual. O transcript fica no backend e cada conversa só é devolvida mediante o seu identificador aleatório; não existe lista global de conversas.
- O histórico de sessão fica apenas na memória do processo por até duas horas. A lista pode continuar a mostrar uma conversa cujo transcript já expirou ou foi perdido num reinício; a interface avisa que o histórico temporário deixou de estar disponível.
- Mensagens de erro devolvidas ao browser não incluem respostas brutas do fornecedor nem valores de segredos. Os pedidos enviados ao fornecedor podem estar sujeitos às respectivas políticas de privacidade e retenção.
- Sem chaves, a aplicação informa que o serviço não está configurado; não simula respostas de IA.

## Testes offline

Sem usar chaves reais nem fazer pedidos externos:

```bash
# Testes offline removidos do repositório; o teste real do chatbot foi feito com Playwright contra o servidor local.
```

Os testes automáticos antigos foram removidos do repositório.

## Supabase

A preparação segura está documentada em `SUPABASE_SETUP.md`. O backend lê configuração apenas do ambiente do servidor e `GET /api/supabase/status` devolve readiness sem valores de chaves. A integração de autenticação, persistência e Storage ainda não está concluída; não trate a presença de variáveis como prova de conexão. A migração SQL inicial fica em `supabase/migrations/202612020001_initial_schema.sql` e deve ser revista antes de aplicação.

A chave secreta partilhada na conversa deve ser revogada e substituída. Configure chaves apenas no gestor de segredos do servidor; nunca no frontend ou no repositório.

## Referências técnicas

- [OpenRouter: API Responses](https://openrouter.ai/docs/api_reference/overview)
