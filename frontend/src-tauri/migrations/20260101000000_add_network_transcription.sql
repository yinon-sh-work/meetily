-- Migration: Network (OpenAI-compatible) transcription provider
-- Stores the server endpoint and API key for provider "networkWhisper".
ALTER TABLE transcript_settings ADD COLUMN networkEndpoint TEXT;
ALTER TABLE transcript_settings ADD COLUMN networkApiKey TEXT;
