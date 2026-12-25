import {
  ChevronDown,
  ChevronUp,
  LoaderCircle,
  MapPin,
  Search,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";

import {
  LAHORE_LOCATION,
  searchLocations,
  type LocationOption,
} from "../lib/location";

interface LocationPickerProps {
  location: LocationOption;
  onSelect: (location: LocationOption) => void;
}

export function LocationPicker({
  location,
  onSelect,
}: LocationPickerProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<LocationOption[]>([]);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const requestIdRef = useRef(0);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    inputRef.current?.focus();
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  const runSearch = async (value: string) => {
    const requestId = ++requestIdRef.current;
    setError(null);
    if (value.trim().length < 2) {
      setResults([]);
      setSearching(false);
      return;
    }
    setSearching(true);
    try {
      const found = await searchLocations(value);
      if (requestId !== requestIdRef.current) return;
      setResults(found);
      if (found.length === 0) {
        setError("No matching places found.");
      }
    } catch (caught) {
      if (requestId !== requestIdRef.current) return;
      setResults([]);
      setError(
        caught instanceof Error ? caught.message : "Location search failed.",
      );
    } finally {
      if (requestId === requestIdRef.current) setSearching(false);
    }
  };

  const choose = (next: LocationOption) => {
    onSelect(next);
    setOpen(false);
    setQuery("");
    setResults([]);
    setError(null);
  };

  return (
    <div className="location-picker" ref={rootRef}>
      {open && (
        <div className="location-picker__panel">
          <div className="location-picker__panel-head">
            <strong>Forecast location</strong>
            <button
              type="button"
              className="location-picker__lahore"
              onClick={() => choose(LAHORE_LOCATION)}
            >
              Use Lahore (trained model)
            </button>
          </div>
          <form
            className="location-picker__form"
            onSubmit={(event) => {
              event.preventDefault();
              void runSearch(query);
            }}
          >
            <span className="location-picker__search-icon" aria-hidden="true">
              {searching ? (
                <LoaderCircle size={14} className="spin" />
              ) : (
                <Search size={14} />
              )}
            </span>
            <input
              ref={inputRef}
              type="search"
              value={query}
              onChange={(event) => {
                const next = event.target.value;
                setQuery(next);
                if (next.trim().length >= 2) {
                  void runSearch(next);
                } else {
                  requestIdRef.current += 1;
                  setResults([]);
                  setError(null);
                  setSearching(false);
                }
              }}
              placeholder="Search any city or place…"
              aria-label="Search forecast location"
              autoComplete="off"
            />
          </form>
          {error && <p className="location-picker__message">{error}</p>}
          {results.length > 0 && (
            <div className="location-picker__results" role="listbox">
              {results.map((result) => (
                <button
                  key={result.id}
                  type="button"
                  role="option"
                  aria-selected={false}
                  className="location-picker__result"
                  onClick={() => choose(result)}
                >
                  <span className="location-picker__result-name">
                    {result.name}
                    {result.countryCode ? `, ${result.countryCode}` : ""}
                  </span>
                  <span className="location-picker__result-meta">
                    {[result.admin1, result.country].filter(Boolean).join(" · ")}
                  </span>
                </button>
              ))}
            </div>
          )}
          {!error && results.length === 0 && !searching && (
            <p className="location-picker__message">
              Type at least 2 characters to search. Lahore uses the trained ML
              forecast; other places use live Open-Meteo forecasts.
            </p>
          )}
        </div>
      )}

      <button
        type="button"
        className="location-picker__trigger"
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen((current) => !current)}
      >
        <MapPin size={14} aria-hidden="true" />
        <span className="location-picker__label">
          {location.name}
          {location.countryCode ? `, ${location.countryCode}` : ""}
        </span>
        {open ? (
          <ChevronUp size={14} aria-hidden="true" />
        ) : (
          <ChevronDown size={14} aria-hidden="true" />
        )}
      </button>
    </div>
  );
}
