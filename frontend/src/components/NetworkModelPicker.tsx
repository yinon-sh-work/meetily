import { useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { Label } from './ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui/select';
import { Loader2, RefreshCw } from 'lucide-react';

/**
 * Model field for OpenAI-compatible servers: a text input plus a "Load models"
 * button that asks the server (GET /models) which models this key may use.
 * Used by the summary (Custom OpenAI) and the network transcription settings.
 */
export interface NetworkModelPickerProps {
  endpoint: string;
  apiKey: string;
  value: string;
  onChange: (model: string) => void;
  /** Only used to rank likely candidates first (e.g. whisper models for transcription). */
  kind: 'transcription' | 'summary';
}

const TRANSCRIPTION_HINT = /whisper|transcri|parakeet|speech|stt/i;
const NON_CHAT_HINT = /whisper|embed|e5|nomic|rerank|tts|transcri/i;

export function sortModelsFor(kind: 'transcription' | 'summary', models: string[]): string[] {
  const matches = (m: string) =>
    kind === 'transcription' ? TRANSCRIPTION_HINT.test(m) : !NON_CHAT_HINT.test(m);
  return [...models].sort((a, b) => Number(matches(b)) - Number(matches(a)) || a.localeCompare(b));
}

export function NetworkModelPicker({ endpoint, apiKey, value, onChange, kind }: NetworkModelPickerProps) {
  const [models, setModels] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);

  const loadModels = async () => {
    if (!endpoint.trim()) {
      toast.error('Enter the server endpoint first');
      return;
    }
    setLoading(true);
    try {
      const ids = await invoke<string[]>('api_list_openai_models', {
        endpoint: endpoint.trim(),
        apiKey: apiKey.trim() || null,
      });
      const sorted = sortModelsFor(kind, ids);
      setModels(sorted);
      if (sorted.length === 0) {
        toast.warning('The server returned no models for this key');
      } else {
        toast.success(`Found ${sorted.length} models`);
      }
    } catch (err) {
      setModels([]);
      toast.error('Could not load models', { description: String(err) });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-2">
      <div className="flex gap-2">
        <Input
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={kind === 'transcription' ? 'whisper-large-v3-turbo' : 'Qwen/Qwen3.6-27B-FP8'}
        />
        <Button type="button" variant="outline" onClick={loadModels} disabled={loading} title="Load the models this key may use">
          {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
          <span className="ml-2">Load models</span>
        </Button>
      </div>
      {models.length > 0 && (
        <Select value={models.includes(value) ? value : undefined} onValueChange={onChange}>
          <SelectTrigger>
            <SelectValue placeholder="Choose from the server's models" />
          </SelectTrigger>
          <SelectContent>
            {models.map((m) => (
              <SelectItem key={m} value={m}>
                {m}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}
    </div>
  );
}

export function FieldLabel({ children }: { children: React.ReactNode }) {
  return <Label className="block text-sm font-medium text-gray-700 mb-1">{children}</Label>;
}
