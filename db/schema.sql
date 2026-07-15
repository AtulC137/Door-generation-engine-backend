-- Door Design Studio RAG – PostgreSQL schema

-- Projects (organize designs by architectural context)
CREATE TABLE IF NOT EXISTS projects (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Add system_prompt_override to projects for existing DBs
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'projects' AND column_name = 'system_prompt_override'
    ) THEN
        ALTER TABLE projects ADD COLUMN system_prompt_override TEXT;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_projects_created_at ON projects(created_at DESC);

-- Asset library (handles, glass, textures, frame_styles)
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    structured_description TEXT,
    compatibility_tags TEXT[] DEFAULT '{}',
    image_path TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_assets_category ON assets(category);

-- Generation runs (traceability)
CREATE TABLE IF NOT EXISTS runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    door_image_path TEXT,
    context_text TEXT,
    prompt TEXT,
    generated_path TEXT,
    retrieved_asset_ids JSONB DEFAULT '[]',
    similarity_scores JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Add project_id to runs for existing DBs (no-op if column exists)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'runs' AND column_name = 'project_id'
    ) THEN
        ALTER TABLE runs ADD COLUMN project_id UUID REFERENCES projects(id) ON DELETE SET NULL;
    END IF;
END $$;

-- Add output_size, selected_references, door_analysis, system_prompt_used to runs
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'runs' AND column_name = 'output_size') THEN
        ALTER TABLE runs ADD COLUMN output_size TEXT;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'runs' AND column_name = 'selected_references') THEN
        ALTER TABLE runs ADD COLUMN selected_references JSONB DEFAULT '{}';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'runs' AND column_name = 'door_analysis') THEN
        ALTER TABLE runs ADD COLUMN door_analysis TEXT;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'runs' AND column_name = 'system_prompt_used') THEN
        ALTER TABLE runs ADD COLUMN system_prompt_used TEXT;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_project_id ON runs(project_id);
