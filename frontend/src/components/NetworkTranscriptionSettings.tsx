import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { NetworkModelPicker, FieldLabel } from './NetworkModelPicker';

export interface NetworkTranscriptionSettingsProps {
  /** Model currently saved for the network provider (if it is the active provider). */
  savedModel?: string;
  /** Called after the settings were saved and the provider switched to the network server. */
  onSaved: (model: string, apiKey: string) => void;
}

/** Settings panel for transcribing through an OpenAI-compatible server on the user's network. */
export function NetworkTranscriptionSettings({ savedModel, onSaved }: NetworkTranscriptionSettingsProps) {
  const [endpoint, setEndpoint] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [model, setModel] = useState(savedModel ?? '');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    invoke<string>('api_get_network_transcription_endpoint').then((e) => setEndpoint(e || '')).catch(() => {});
    invoke<string>('api_get_transcript_api_key', { provider: 'networkWhisper' })
      .then((k) => setApiKey(k || ''))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (savedModel) setModel(savedModel);
  }, [savedModel]);

  const test = async () => {
    setBusy(true);
    try {
      const res = await invoke<{ message: string }>('api_test_network_transcription', {
        endpoint: endpoint.trim(),
        apiKey: apiKey.trim() || null,
        model: model.trim(),
      });
      toast.success(res.message);
    } catch (err) {
      toast.error('Connection test failed', { description: String(err) });
    } finally {
      setBusy(false);
    }
  };

  const save = async () => {
    if (!endpoint.trim() || !model.trim()) {
      toast.error('Endpoint and model are required');
      return;
    }
    setBusy(true);
    try {
      await invoke('api_save_network_transcription_endpoint', { endpoint: endpoint.trim() });
      await invoke('api_save_transcript_config', {
        provider: 'networkWhisper',
        model: model.trim(),
        apiKey: apiKey.trim() || null,
      });
      toast.success('Network transcription saved and selected');
      onSaved(model.trim(), apiKey.trim());
    } catch (err) {
      toast.error('Failed to save', { description: String(err) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mt-6 space-y-4 mx-1">
      <p className="text-sm text-gray-600">
        Audio is sent to your own server (an OpenAI-compatible <code>/audio/transcriptions</code> endpoint, e.g. LiteLLM)
        instead of being transcribed on this computer.
      </p>
      <div>
        <FieldLabel>Endpoint (ends with /v1)</FieldLabel>
        <Input value={endpoint} onChange={(e) => setEndpoint(e.target.value)} placeholder="https://your-ai-server/v1" />
      </div>
      <div>
        <FieldLabel>API key</FieldLabel>
        <Input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder="sk-..." />
      </div>
      <div>
        <FieldLabel>Model</FieldLabel>
        <NetworkModelPicker kind="transcription" endpoint={endpoint} apiKey={apiKey} value={model} onChange={setModel} />
      </div>
      <div className="flex gap-2">
        <Button type="button" variant="outline" onClick={test} disabled={busy || !endpoint.trim() || !model.trim()}>
          Test connection
        </Button>
        <Button type="button" onClick={save} disabled={busy}>
          Save and use
        </Button>
      </div>
    </div>
  );
}
