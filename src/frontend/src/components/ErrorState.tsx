// Shown in place of the grain card when generating fails (docs/ms4/frontend_redesign.md 5.8):
// what went wrong, in the API's own words, and what to do next.
import { Button } from "@/components/ui/button";

interface Props {
  message: string;
  onRetry: () => void;
  onEditBrief: () => void;
}

export default function ErrorState({ message, onRetry, onEditBrief }: Props) {
  return (
    <div role="alert" className="rounded-[18px] border border-[#f0e3e8] bg-white px-6 py-5">
      <p className="text-[15px] leading-relaxed text-ink [overflow-wrap:anywhere]">{message}</p>
      <div className="mt-4 flex items-center gap-4">
        <Button variant="outline" onClick={onRetry} className="h-auto rounded-lg px-3.5 py-2 text-sm">
          Try again
        </Button>
        <button type="button" onClick={onEditBrief} className="text-sm text-brand hover:underline">
          Edit brief
        </button>
      </div>
    </div>
  );
}
