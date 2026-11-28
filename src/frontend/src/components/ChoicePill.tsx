// A pink pill in the brief sentence that opens a menu of choices (length, tone, ranked by),
// docs/ms4/frontend_redesign.md 5.4. Built on shadcn/ui's Select (Radix): keyboard support,
// listbox semantics and positioning come from there; the look is ours.
import { CheckIcon, ChevronDownIcon } from "lucide-react";
import { Select as SelectPrimitive } from "radix-ui";
import { Select, SelectContent, SelectSeparator } from "@/components/ui/select";
import { CUSTOM_TONE, type Option } from "@/lib/options";

const CUSTOM = "__custom__"; // the "Describe your own…" item; Radix item values must be strings

interface Props<V extends string | number> {
  label: string; // accessible name, e.g. "Length" -> the pill reads "Length: 30-second"
  value: V;
  options: Option<V>[];
  onChange: (value: V) => void;
  onCustom?: () => void; // adds "Describe your own…" at the end of the menu
}

export default function ChoicePill<V extends string | number>({
  label,
  value,
  options,
  onChange,
  onCustom,
}: Props<V>) {
  const current = options.find((o) => o.value === value) ?? options[0];

  function pick(chosen: string) {
    if (chosen === CUSTOM) return onCustom?.();
    const option = options.find((o) => String(o.value) === chosen); // back from string to the typed value
    if (option) onChange(option.value);
  }

  return (
    <Select value={String(value)} onValueChange={pick}>
      <SelectPrimitive.Trigger
        aria-label={`${label}: ${current.label}`}
        className="group mx-[3px] inline-flex items-center gap-1.5 rounded-[10px] border-[1.5px] border-transparent bg-pill px-3 align-baseline leading-[1.45] font-semibold transition-colors outline-none hover:bg-pill-hover focus-visible:border-brand focus-visible:shadow-[0_0_0_4px_rgba(185,35,82,.14)] data-[state=open]:border-brand data-[state=open]:shadow-[0_0_0_4px_rgba(185,35,82,.14)]"
      >
        {current.label}
        <ChevronDownIcon
          className="size-3 text-brand transition-transform group-data-[state=open]:rotate-180"
          strokeWidth={2.5}
        />
      </SelectPrimitive.Trigger>

      <SelectContent
        position="popper"
        align="start"
        sideOffset={8}
        className="min-w-[250px] rounded-xl p-1.5 text-[15px] tracking-normal shadow-[0_18px_40px_rgba(29,29,31,.13),0_2px_6px_rgba(29,29,31,.06)] ring-1 ring-line"
      >
        {options.map((o) => (
          <MenuItem key={String(o.value)} value={String(o.value)} label={o.label} hint={o.hint} />
        ))}
        {onCustom && (
          <>
            <SelectSeparator className="mx-1.5 my-1.5 bg-line" />
            <MenuItem value={CUSTOM} label={CUSTOM_TONE.label} hint={CUSTOM_TONE.hint} />
          </>
        )}
      </SelectContent>
    </Select>
  );
}

// One row of the menu: the label (what the pill will show), a grey hint under it, a check when selected.
function MenuItem({ value, label, hint }: { value: string; label: string; hint: string }) {
  return (
    <SelectPrimitive.Item
      value={value}
      textValue={label} // typeahead matches the label, not the hint
      className="flex cursor-pointer items-center justify-between gap-4 rounded-lg px-3 py-2 outline-none select-none data-highlighted:bg-accent data-[state=checked]:font-semibold"
    >
      <span>
        <SelectPrimitive.ItemText>{label}</SelectPrimitive.ItemText>
        <span className="mt-px block text-[13px] font-normal text-muted-foreground">{hint}</span>
      </span>
      <SelectPrimitive.ItemIndicator>
        <CheckIcon className="size-4 text-brand" strokeWidth={2.5} />
      </SelectPrimitive.ItemIndicator>
    </SelectPrimitive.Item>
  );
}
