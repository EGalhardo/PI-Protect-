-- Supabase starter schema for Protect IP.
-- Review and apply from the Supabase SQL Editor after rotating any exposed secret key.
-- This migration is idempotent for tables/policies/buckets where practical.

create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  full_name text not null default '',
  email text not null default '',
  whatsapp text not null default '',
  avatar_path text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.projects (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  name text not null check (char_length(name) between 1 and 160),
  description text not null default '' check (char_length(description) <= 4000),
  status text not null default 'active' check (status in ('active','archived')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists projects_user_updated_idx on public.projects(user_id, updated_at desc);

create table if not exists public.project_documents (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  project_id uuid references public.projects(id) on delete set null,
  title text not null check (char_length(title) between 1 and 200),
  document_type text not null default 'other' check (char_length(document_type) <= 80),
  status text not null default 'review' check (status in ('review','ready','archived')),
  original_name text not null check (char_length(original_name) between 1 and 255),
  object_path text not null unique,
  content_type text not null,
  size_bytes bigint not null check (size_bytes between 1 and 10485760),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists project_documents_user_created_idx on public.project_documents(user_id, created_at desc);
create index if not exists project_documents_project_idx on public.project_documents(project_id);

create or replace function public.set_updated_at()
returns trigger language plpgsql set search_path = public as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists profiles_set_updated_at on public.profiles;
create trigger profiles_set_updated_at before update on public.profiles
for each row execute function public.set_updated_at();
drop trigger if exists projects_set_updated_at on public.projects;
create trigger projects_set_updated_at before update on public.projects
for each row execute function public.set_updated_at();
drop trigger if exists project_documents_set_updated_at on public.project_documents;
create trigger project_documents_set_updated_at before update on public.project_documents
for each row execute function public.set_updated_at();

create or replace function public.handle_new_auth_user()
returns trigger language plpgsql security definer set search_path = public as $$
begin
  insert into public.profiles (id, full_name, email)
  values (
    new.id,
    coalesce(new.raw_user_meta_data->>'full_name', ''),
    coalesce(new.email, '')
  )
  on conflict (id) do update set email = excluded.email;
  return new;
end;
$$;
drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created after insert on auth.users
for each row execute function public.handle_new_auth_user();

alter table public.profiles enable row level security;
alter table public.projects enable row level security;
alter table public.project_documents enable row level security;

drop policy if exists "profile_select_own" on public.profiles;
create policy "profile_select_own" on public.profiles for select to authenticated using (id = (select auth.uid()));
drop policy if exists "profile_insert_own" on public.profiles;
create policy "profile_insert_own" on public.profiles for insert to authenticated with check (id = (select auth.uid()));
drop policy if exists "profile_update_own" on public.profiles;
create policy "profile_update_own" on public.profiles for update to authenticated using (id = (select auth.uid())) with check (id = (select auth.uid()));

drop policy if exists "projects_select_own" on public.projects;
create policy "projects_select_own" on public.projects for select to authenticated using (user_id = (select auth.uid()));
drop policy if exists "projects_insert_own" on public.projects;
create policy "projects_insert_own" on public.projects for insert to authenticated with check (user_id = (select auth.uid()));
drop policy if exists "projects_update_own" on public.projects;
create policy "projects_update_own" on public.projects for update to authenticated using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
drop policy if exists "projects_delete_own" on public.projects;
create policy "projects_delete_own" on public.projects for delete to authenticated using (user_id = (select auth.uid()));

drop policy if exists "project_documents_select_own" on public.project_documents;
create policy "project_documents_select_own" on public.project_documents for select to authenticated using (user_id = (select auth.uid()));
drop policy if exists "project_documents_insert_own" on public.project_documents;
create policy "project_documents_insert_own" on public.project_documents for insert to authenticated with check (
  user_id = (select auth.uid()) and
  (project_id is null or exists (
    select 1 from public.projects p where p.id = project_id and p.user_id = (select auth.uid())
  ))
);
drop policy if exists "project_documents_update_own" on public.project_documents;
create policy "project_documents_update_own" on public.project_documents for update to authenticated using (user_id = (select auth.uid())) with check (
  user_id = (select auth.uid()) and
  (project_id is null or exists (
    select 1 from public.projects p where p.id = project_id and p.user_id = (select auth.uid())
  ))
);
drop policy if exists "project_documents_delete_own" on public.project_documents;
create policy "project_documents_delete_own" on public.project_documents for delete to authenticated using (user_id = (select auth.uid()));

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values
  ('profile-avatars', 'profile-avatars', false, 5242880, array['image/jpeg','image/png','image/webp']),
  ('project-documents', 'project-documents', false, 10485760, array['application/pdf','image/jpeg','image/png','image/webp','application/msword','application/vnd.openxmlformats-officedocument.wordprocessingml.document','application/vnd.ms-excel','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'])
on conflict (id) do update set public = excluded.public, file_size_limit = excluded.file_size_limit, allowed_mime_types = excluded.allowed_mime_types;

drop policy if exists "avatar_read_own" on storage.objects;
create policy "avatar_read_own" on storage.objects for select to authenticated using (
  bucket_id = 'profile-avatars' and (storage.foldername(name))[1] = (select auth.uid())::text
);
drop policy if exists "avatar_insert_own" on storage.objects;
create policy "avatar_insert_own" on storage.objects for insert to authenticated with check (
  bucket_id = 'profile-avatars' and (storage.foldername(name))[1] = (select auth.uid())::text
);
drop policy if exists "avatar_update_own" on storage.objects;
create policy "avatar_update_own" on storage.objects for update to authenticated using (
  bucket_id = 'profile-avatars' and (storage.foldername(name))[1] = (select auth.uid())::text
) with check (
  bucket_id = 'profile-avatars' and (storage.foldername(name))[1] = (select auth.uid())::text
);
drop policy if exists "avatar_delete_own" on storage.objects;
create policy "avatar_delete_own" on storage.objects for delete to authenticated using (
  bucket_id = 'profile-avatars' and (storage.foldername(name))[1] = (select auth.uid())::text
);

drop policy if exists "documents_read_own" on storage.objects;
create policy "documents_read_own" on storage.objects for select to authenticated using (
  bucket_id = 'project-documents' and (storage.foldername(name))[1] = (select auth.uid())::text
);
drop policy if exists "documents_insert_own" on storage.objects;
create policy "documents_insert_own" on storage.objects for insert to authenticated with check (
  bucket_id = 'project-documents' and (storage.foldername(name))[1] = (select auth.uid())::text
);
drop policy if exists "documents_update_own" on storage.objects;
create policy "documents_update_own" on storage.objects for update to authenticated using (
  bucket_id = 'project-documents' and (storage.foldername(name))[1] = (select auth.uid())::text
) with check (
  bucket_id = 'project-documents' and (storage.foldername(name))[1] = (select auth.uid())::text
);
drop policy if exists "documents_delete_own" on storage.objects;
create policy "documents_delete_own" on storage.objects for delete to authenticated using (
  bucket_id = 'project-documents' and (storage.foldername(name))[1] = (select auth.uid())::text
);
