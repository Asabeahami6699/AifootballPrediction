-- ============================================================================
-- Edge Football Analytics — Supabase Schema
-- Run this once in: Supabase Dashboard -> SQL Editor -> New Query -> Run
-- ============================================================================

create table if not exists public.bankroll_settings (
  id int primary key default 1,
  starting_bankroll double precision not null default 1000.0,
  updated_at timestamptz not null default now()
);

insert into public.bankroll_settings (id, starting_bankroll)
values (1, 1000.0)
on conflict (id) do nothing;

create table if not exists public.bets (
  id text primary key,
  created_at text not null,
  date text not null,
  league text not null,
  match text not null,
  market text not null,
  pick text not null,
  line double precision,
  odds double precision not null,
  stake double precision not null,
  model_prob double precision,
  market_prob double precision,
  ev double precision,
  status text not null default 'open',
  notes text not null default ''
);

create index if not exists idx_bets_date on public.bets (date desc);

create table if not exists public.prediction_history (
  pred_key text primary key,
  match_date text not null,
  league text not null,
  home text not null,
  away text not null,
  status text not null default 'pending',
  payload jsonb not null,
  updated_at timestamptz not null default now()
);

create index if not exists idx_pred_history_date on public.prediction_history (match_date desc);
create index if not exists idx_pred_history_status on public.prediction_history (status);

create table if not exists public.app_meta (
  key text primary key,
  value text
);

-- Enable Row Level Security (your FastAPI backend uses SUPABASE_SECRET_KEY,
-- which maps to `service_role` and securely bypasses RLS while keeping public access locked down)
alter table public.bankroll_settings enable row level security;
alter table public.bets enable row level security;
alter table public.prediction_history enable row level security;
alter table public.app_meta enable row level security;

-- Grant explicit table privileges to `service_role` (required on newer Supabase projects)
grant usage on schema public to service_role;
grant all on table public.bankroll_settings to service_role;
grant all on table public.bets to service_role;
grant all on table public.prediction_history to service_role;
grant all on table public.app_meta to service_role;
