import type { ReactNode } from "react";

/**
 * The shared two-column lesson layout. The explanation is deliberately first in
 * the DOM as well as on screen: mobile users get the same reading order, while
 * desktop users get a stable explanation/3D split instead of four unrelated
 * page layouts.
 */
export function LessonWorkspace({
  mode,
  explanation,
  scene,
  tokenSync,
  className = "",
}: {
  mode: string;
  explanation: ReactNode;
  scene: ReactNode;
  tokenSync?: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`lesson-workspace training-grid ${className}`}
      data-lesson-workspace={mode}
    >
      <div className="lesson-explanation training-panel min-h-0" data-explanation-panel>
        {tokenSync}
        {explanation}
      </div>
      <div className="lesson-scene training-scene min-h-0" data-scene-panel>
        {scene}
      </div>
    </div>
  );
}
