// What a screen shows when it has nothing yet: one sentence and the action that fills it.
import { Button } from "@/components/ui/button";

interface Props {
  message: string;
  actionLabel: string;
  onAction: () => void;
}

export default function EmptyState({ message, actionLabel, onAction }: Props) {
  return (
    <div className="flex items-center justify-between gap-4 rounded-[14px] border border-line bg-white px-6 py-5">
      <p className="text-[15px] text-ink-2">{message}</p>
      <Button variant="outline" onClick={onAction} className="h-auto rounded-lg px-3.5 py-2 text-sm">
        {actionLabel}
      </Button>
    </div>
  );
}
