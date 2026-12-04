# Protect IP — assistente IA no servidor

O chatbot mantém o endpoint FastAPI `/api/chat`, a recuperação dos documentos do IAPI/SENADIAC e o formato actual de resposta. A configuração prefere o modelo Codex através do endpoint Responses da OpenRouter. Se o Codex atingir o limite temporário, o backend pode recorrer à integração directa OpenAI já existente. Sem uma chave OpenRouter, continua a usar a configuração OpenAI existente.

## Codex e compatibilidade

Codex é uma família de modelos/workflows de programação, não uma chave especial de autenticação nem um comando de terminal apropriado para servir conversas web. A ficha oficial da OpenAI indica que `gpt-5-codex` está encerrado; não o usamos directamente na API OpenAI. A OpenRouter documenta um endpoint compatível com Responses e lista `openai/gpt-5.3-codex`; este é o identificador configurado como padrão para a rota Codex. A disponibilidade efectiva depende da conta, do modelo e dos fornecedores apresentados no catálogo no momento do uso.

O backend não chama um Codex CLI interactivo. Usa HTTPX, que já faz parte do projecto, para enviar a conversa ao endpoint Responses da OpenRouter. O `OPENAI_API_KEY` actual continua separado, no seu endpoint oficial, como alternativa já existente.

## Acção de segurança imediata

As chaves que foram coladas na conversa devem ser consideradas **expostas**. Revoga-as no painel de cada serviço e cria chaves novas. Não vou reutilizar nem copiar os valores expostos. Só introduzas as novas chaves no gestor de segredos do servidor, depois de as revogares.

## Configuração no servidor

Define as variáveis no alojamento do backend (ou num `.env` local que não seja versionado):

```env
OPENROUTER_API_KEY=<nova chave OpenRouter, depois de revogar a anterior>
OPENROUTER_MODEL=openai/gpt-5.3-codex
OPENROUTER_API_URL=https://openrouter.ai/api/v1/responses
OPENROUTER_HTTP_REFERER=
CODEX_CIRCUIT_SECONDS=120
OPENAI_API_KEY=<chave OpenAI nova, opcional como alternativa>
OPENAI_MODEL=gpt-6.2-sol
OPENAI_API_URL=https://api.openai.com/v1/responses
PI_MAX_MESSAGE_CHARS=4000
PI_MAX_HISTORY_CHARS=24000
PI_MAX_OUTPUT_TOKENS=900
```

`.env.example` contém apenas nomes e valores predefinidos não secretos. `.gitignore` ignora `.env` e variantes, mantendo `.env.example`. Não existe ficheiro `.env` com credenciais neste workspace. As chaves não são expostas ao browser; `/api/status` devolve apenas indicadores booleanos de configuração.

## Protecções e limites

- Um circuit breaker em memória por fornecedor/modelo suspende temporariamente chamadas após HTTP 429. Se o Codex estiver limitado e existir uma chave OpenAI configurada, a chamada pode seguir pela integração OpenAI já existente.
- O histórico é validado e limitado antes de ser enviado; mensagens inválidas são descartadas e contexto antigo é removido primeiro.
- A lista de conversas guarda apenas identificador, título curto e data em `sessionStorage` no separador actual. O transcript fica no backend e cada conversa só é devolvida mediante o seu identificador aleatório; não existe lista global de conversas.
- O histórico de sessão fica apenas na memória do processo por até duas horas. A lista pode continuar a mostrar uma conversa cujo transcript já expirou ou foi perdido num reinício; a interface avisa que o histórico temporário deixou de estar disponível.
- Mensagens de erro devolvidas ao browser não incluem respostas brutas do fornecedor nem valores de segredos. Os pedidos enviados ao fornecedor podem estar sujeitos às respectivas políticas de privacidade e retenção.
- Sem chaves, a aplicação informa que o serviço não está configurado; não simula respostas de IA.

## Testes offline

Sem usar chaves reais nem fazer pedidos externos:

```bash
python3 test_codex_integration.py
node test_playwright_chatbot.cjs
```

O teste Python usa fornecedores simulados para validar recuperação documental, histórico/reset, consulta isolada do transcript, rota Codex, formato do pedido Responses, fallback OpenAI em HTTP 429, circuito, limites de entrada, ausência de chaves e higiene do frontend/configuração. O Playwright verifica a criação e selecção na lista de conversas e o fluxo da interface; nenhum dos testes prova que uma chave real esteja activa.

## Supabase

A preparação segura está documentada em `SUPABASE_SETUP.md`. O backend lê configuração apenas do ambiente do servidor e `GET /api/supabase/status` devolve readiness sem valores de chaves. A integração de autenticação, persistência e Storage ainda não está concluída; não trate a presença de variáveis como prova de conexão. A migração SQL inicial fica em `supabase/migrations/202612020001_initial_schema.sql` e deve ser revista antes de aplicação.

A chave secreta partilhada na conversa deve ser revogada e substituída. Configure chaves apenas no gestor de segredos do servidor; nunca no frontend ou no repositório.

## Referências técnicas

- [OpenAI: catálogo de modelos e estados](https://developers.openai.com/api/docs/models/all)
- [OpenAI: ficha de GPT-5-Codex](https://developers.openai.com/api/docs/models/gpt-5-codex)
- [OpenRouter: API Responses](https://openrouter.ai/docs/api_reference/overview)
- [OpenRouter: GPT-5.3-Codex](https://openrouter.ai/openai/gpt-5.3-codex)
