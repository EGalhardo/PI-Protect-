-- Entrevista Inteligente Adaptativa (fase 1): estado guardado por utilizador.
-- Cada linha pertence a um só utilizador (user_id = auth.uid()); RLS impede leitura ou escrita de outras contas.
-- Os dados não são usados para treino de modelos.

create table if not exists public.interviews (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  description text not null check (char_length(description) between 1 and 6000),
  state jsonb not null default '{}'::jsonb,
  status text not null default 'em_curso' check (status in ('em_curso', 'concluida')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists interviews_user_updated_idx on public.interviews (user_id, updated_at desc);

alter table public.interviews enable row level security;

drop policy if exists interviews_owner_all on public.interviews;
create policy interviews_owner_all on public.interviews
  for all to authenticated
  using (user_id = (select auth.uid()))
  with check (user_id = (select auth.uid()));

revoke all on public.interviews from anon, authenticated;
grant select, insert, update, delete on public.interviews to authenticated;
