'use client';

import React from 'react';
import {
  ArrowDown,
  ArrowRight,
  BellRing,
  Download,
  FileText,
  MapPin,
  PhoneCall,
  ShieldAlert,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { CitationClause } from '../lib/types';
import { normalizeBrokenSpacing } from '../lib/normalize-broken-spacing';

function EvacuationFlow() {
  const steps = [
    {
      title: 'Check official alerts',
      description: 'Follow local emergency instructions. This image report cannot decide whether you should leave.',
      icon: BellRing,
    },
    {
      title: 'Use an official route',
      description: 'Use only a route and shelter designated by local authorities.',
      icon: MapPin,
    },
    {
      title: 'If blocked, do not enter',
      description: 'Never enter floodwater. Contact local emergency services for instructions.',
      icon: ShieldAlert,
    },
  ];

  return (
    <section
      aria-labelledby="evacuation-flow-title"
      className="rounded-xl border border-amber-200 bg-amber-50/70 p-4"
    >
      <div className="mb-1 flex items-center gap-2 text-sm font-bold text-amber-950">
        <ShieldAlert aria-hidden="true" className="h-4 w-4 text-amber-700" />
        <h2 id="evacuation-flow-title">Evacuation safety flow</h2>
      </div>
      <p className="mb-4 text-xs leading-5 text-amber-900">
        This report is not an evacuation order and cannot identify safe roads. Follow current
        instructions from local emergency services.
      </p>

      <div
        aria-label="Check official alerts, follow an official route if instructed, and contact emergency services if blocked"
        className="grid grid-cols-1 items-stretch gap-2 md:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)_auto_minmax(0,1fr)]"
      >
        {steps.map((step, index) => {
          const Icon = step.icon;
          return (
            <React.Fragment key={step.title}>
              <div className="rounded-lg border border-white bg-white p-3 shadow-sm">
                <div className="mb-2 flex items-center gap-2 text-xs font-bold text-slate-900">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-cyan-100 text-cyan-900">
                    {index + 1}
                  </span>
                  <Icon aria-hidden="true" className="h-4 w-4 text-cyan-800" />
                  <span>{step.title}</span>
                </div>
                <p className="text-xs leading-5 text-slate-700">{step.description}</p>
              </div>
              {index < steps.length - 1 && (
                <>
                  <ArrowRight aria-hidden="true" className="hidden h-4 w-4 self-center text-cyan-700 md:block" />
                  <ArrowDown aria-hidden="true" className="mx-auto h-4 w-4 text-cyan-700 md:hidden" />
                </>
              )}
            </React.Fragment>
          );
        })}
      </div>

      <div className="mt-3 grid gap-2 md:grid-cols-2">
        <div className="rounded-lg border border-amber-200 bg-amber-100/70 p-3 text-xs leading-5 text-amber-950">
          <strong>If you cannot leave safely:</strong> Move to a higher safe place away from
          floodwater and electrical hazards. Contact local emergency services and share your
          location.
        </div>
        <div className="flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs font-semibold leading-5 text-rose-900">
          <PhoneCall aria-hidden="true" className="h-4 w-4 shrink-0" />
          Never walk, swim, or drive through floodwater.
        </div>
      </div>
    </section>
  );
}

interface MarkdownNode {
  type: string;
  value?: string;
  url?: string;
  children?: MarkdownNode[];
}

function remarkCitations() {
  return (tree: MarkdownNode) => {
    const transform = (node: MarkdownNode) => {
      if (!node.children) return;
      node.children = node.children.flatMap((child) => {
        if (child.type !== 'text' || !child.value) {
          transform(child);
          return [child];
        }
        const parts = child.value.split(/(\[\[[A-Za-z0-9.-]+\]\])/g).filter(Boolean);
        return parts.map((part): MarkdownNode => {
          const citation = part.match(/^\[\[([A-Za-z0-9.-]+)\]\]$/);
          return citation
            ? {
                type: 'link',
                url: `#citation:${citation[1]}`,
                children: [{ type: 'text', value: `[${citation[1]}]` }],
              }
            : { type: 'text', value: part };
        });
      });
    };
    transform(tree);
  };
}

interface SitrepStreamProps {
  content: string;
  citations?: CitationClause[];
  proactiveNotes?: string[];
  onCitationClick?: (citation: CitationClause) => void;
  onExportPDF?: () => void;
  onExportDOCX?: () => void;
}

export const SitrepStream: React.FC<SitrepStreamProps> = ({
  content,
  citations = [],
  proactiveNotes = [],
  onCitationClick,
  onExportPDF,
  onExportDOCX,
}) => {
  return (
    <div className="w-full bg-white border border-slate-200 rounded-xl p-5 space-y-4 shadow-xs">
      {/* Header bar */}
      <div className="flex items-center justify-between pb-3 border-b border-slate-200">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-xs uppercase tracking-wider text-slate-900 font-semibold">
            FloodSense report
          </span>
        </div>

        {/* Export action buttons */}
        <div className="flex items-center space-x-2">
          <button
            onClick={onExportPDF}
            className="flex items-center space-x-1 px-2.5 py-1 bg-white hover:bg-slate-50 border border-slate-200 rounded-lg text-[10px] font-mono text-slate-700 transition-colors shadow-2xs"
          >
            <Download className="w-3 h-3 text-cyan-600" />
            <span>PDF</span>
          </button>
          <button
            onClick={onExportDOCX}
            className="flex items-center space-x-1 px-2.5 py-1 bg-white hover:bg-slate-50 border border-slate-200 rounded-lg text-[10px] font-mono text-slate-700 transition-colors shadow-2xs"
          >
            <FileText className="w-3 h-3 text-slate-500" />
            <span>DOCX</span>
          </button>
        </div>
      </div>

      {/* Main text content */}
      <div className="sitrep-content max-w-none text-sm text-slate-700 leading-relaxed font-sans">
        <ReactMarkdown
          remarkPlugins={[remarkGfm, remarkCitations]}
          components={{
            h1: ({ children }) => <h1 className="mb-3 mt-5 text-xl font-bold text-slate-950 first:mt-0">{children}</h1>,
            h2: ({ children }) => <h2 className="mb-2 mt-5 border-b border-slate-200 pb-1 text-lg font-bold text-slate-900">{children}</h2>,
            h3: ({ children }) => <h3 className="mb-2 mt-4 text-base font-bold text-slate-900">{children}</h3>,
            h4: ({ children }) => <h4 className="mb-2 mt-4 text-xs font-bold uppercase tracking-wider text-cyan-800">{children}</h4>,
            p: ({ children }) => <p className="my-2 whitespace-pre-wrap leading-6">{children}</p>,
            ul: ({ children }) => <ul className="my-3 list-disc space-y-1 pl-6">{children}</ul>,
            ol: ({ children }) => <ol className="my-3 list-decimal space-y-1 pl-6">{children}</ol>,
            li: ({ children }) => <li className="pl-1 leading-6">{children}</li>,
            blockquote: ({ children }) => (
              <blockquote className="my-4 rounded-r-lg border-l-4 border-cyan-600 bg-cyan-50 px-4 py-2 text-slate-800">
                <div className="mb-1 text-[10px] font-mono font-bold uppercase tracking-wider text-cyan-800">Executive summary</div>
                {children}
              </blockquote>
            ),
            strong: ({ children }) => <strong className="font-semibold text-slate-900">{children}</strong>,
            hr: () => <hr className="my-4 border-slate-200" />,
            table: ({ children }) => (
              <div className="my-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">{children}</table>
              </div>
            ),
            th: ({ children }) => <th className="border border-slate-200 bg-slate-50 px-3 py-2 font-semibold text-slate-900">{children}</th>,
            td: ({ children }) => <td className="border border-slate-200 px-3 py-2 align-top">{children}</td>,
            a: ({ children, href }) => {
              const citationId = href?.startsWith('#citation:') ? href.slice('#citation:'.length) : null;
              const citation = citationId ? citations.find((item) => item.id === citationId) : null;
              if (citationId) {
                return (
                  <button
                    type="button"
                    onClick={() => citation && onCitationClick?.(citation)}
                    title={`Inspect protocol: ${citation?.document || citationId}`}
                    className="mx-0.5 inline-flex rounded border border-cyan-200 bg-cyan-50 px-1.5 py-0.5 font-mono text-[10px] text-cyan-800 hover:bg-cyan-100"
                  >
                    {children}
                  </button>
                );
              }
              return <a href={href} className="text-cyan-800 underline underline-offset-2">{children}</a>;
            },
          }}
        >
          {normalizeBrokenSpacing(content)}
        </ReactMarkdown>
      </div>

      <EvacuationFlow />

      {/* Advisory Footnotes */}
      {proactiveNotes.length > 0 && (
        <div className="pt-3 mt-4 border-t border-slate-200 space-y-1.5 font-mono text-[11px]">
          <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
            Advisory Footnotes
          </div>
          {proactiveNotes.map((note, nIdx) => (
            <div key={nIdx} className="flex items-start space-x-2 text-slate-600">
              <span className="text-cyan-600">&bull;</span>
              <span>{note}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
