# Preparação segura do Supabase

## Estado actual

A aplicação lê a configuração Supabase apenas do ambiente do processo FastAPI e disponibiliza `GET /api/supabase/status`. Esse endpoint devolve apenas indicadores/estado, nunca valores de chaves. A configuração ainda **não activa autenticação, CRUD nem upload**; estes fluxos precisam ser implementados e testados antes de se considerar a integração concluída.

O `.env.example` contém os nomes das variáveis, sem valores. O `.gitignore` já exclui `.env` e variantes. Não foi criado um `.env` e não foram copiados para o workspace os valores partilhados na conversa.

## Antes de activar

1. Revogue no painel Supabase a chave secreta que foi partilhada na conversa e gere uma nova.
2. Configure as variáveis no gestor de segredos do ambiente onde corre o backend (não as cole em HTML, JavaScript, repositório, logs ou nesta documentação): `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `SUPABASE_SECRET_KEY`, `SUPABASE_JWKS_URL` e `SUPABASE_COOKIE_SECURE`.
3. Reinicie o processo FastAPI depois de guardar as variáveis.
4. Reveja e aplique manualmente `supabase/migrations/202612020001_initial_schema.sql` no SQL Editor do projecto. A migração define perfis, projectos, documentos, políticas RLS e buckets privados para avatares e ficheiros.
5. Só depois de implementar as rotas e os fluxos da interface, teste autenticação, permissões por utilizador, upload e recuperação de sessão num ambiente de teste.

A readiness de `/api/supabase/status` verifica apenas a presença das variáveis de configuração necessárias; não faz um pedido de rede nem prova que as credenciais estejam válidas.
