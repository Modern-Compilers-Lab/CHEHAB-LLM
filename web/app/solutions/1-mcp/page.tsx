"use client";

import { MethodToolbar, ResetButton } from "@/components/shared/method-toolbar";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { Button } from "@/components/ui/button";
import { StopCircleIcon } from "lucide-react";
import {
  CapabilityTiles,
  FUNCTIONALITIES,
} from "@/components/solutions/1-mcp/capability-tiles";
import { ConfigBanner } from "@/components/solutions/1-mcp/config-banner";
import { FunctionalityForm } from "@/components/solutions/1-mcp/functionality-form";
import { ModelSelector } from "@/components/solutions/1-mcp/model-selector";
import { useMcpSession } from "./context";

export default function Solution1Page() {
  const {
    messages,
    activeFunctionality,
    formInitial,
    running,
    freeInput,
    setFreeInput,
    isRunning,
    stopAll,
    pickFromTile,
    cancelForm,
    submitForm,
    submitFree,
    selectedModel,
    setSelectedModel,
    serverDefaultModel,
    reset,
  } = useMcpSession();

  return (
    <div className="flex flex-col">
      <MethodToolbar
        left={
          <ModelSelector
            value={selectedModel}
            onChange={setSelectedModel}
            serverDefault={serverDefaultModel}
          />
        }
        right={
          <>
            {isRunning && (
              <Button
                variant="ghost"
                size="sm"
                onClick={stopAll}
                className="h-7 gap-1 px-2 text-[11px]"
              >
                <StopCircleIcon className="size-3" />
                Stop
              </Button>
            )}
            <ResetButton onClick={reset} visible={messages.length > 0} />
          </>
        }
      />
      <ConfigBanner />

      <div className="mx-auto flex h-[calc(100vh-9rem)] w-full max-w-5xl flex-col">
        <ChatPanel
          messages={messages}
          emptyState={<CapabilityTiles onPick={pickFromTile} />}
        >
          {activeFunctionality ? (
            <FunctionalityForm
              key={`form-${activeFunctionality.id}`}
              functionality={activeFunctionality}
              onSubmit={submitForm}
              onCancel={cancelForm}
              running={running}
              initialValues={formInitial}
            />
          ) : (
            <div
              key="free-input"
              className="flex flex-col gap-2 animate-in fade-in slide-in-from-bottom-2 duration-300"
            >
              {messages.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {FUNCTIONALITIES.map((f, i) => (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => pickFromTile(f)}
                      style={{ animationDelay: `${i * 30}ms`, animationFillMode: "both" }}
                      className="rounded-full border bg-background px-2.5 py-1 text-xs text-muted-foreground transition-colors animate-in fade-in slide-in-from-bottom-1 duration-200 hover:border-foreground/40 hover:text-foreground"
                    >
                      {f.title}
                    </button>
                  ))}
                </div>
              )}
              <ExpressionInput
                value={freeInput}
                onChange={setFreeInput}
                onSubmit={() => submitFree()}
                isRunning={isRunning}
                onStop={stopAll}
                placeholder="Paste a VecLang expression, or click a capability above."
              />
            </div>
          )}
        </ChatPanel>
      </div>
    </div>
  );
}
