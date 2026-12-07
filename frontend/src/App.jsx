import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import Header from "./components/Header";
import { tabsFor } from "./lib/roles";
import Tour, { markTourSeen, tourSeen } from "./components/Tour/Tour";
import Sidebar from "./components/Sidebar/Sidebar";
import ChatThread from "./components/Chat/ChatThread";
import ChatInput from "./components/Chat/ChatInput";
import MedicalRecords from "./components/Records/MedicalRecords";
import DeleteAccount from "./components/Records/DeleteAccount";
import Prescriptions from "./components/Prescriptions/Prescriptions";
import EvidenceExplorer from "./components/Evidence/EvidenceExplorer";
import EvaluationDashboard from "./components/EvaluationDashboard";
import AdminConsole from "./components/Admin/AdminConsole";
import LoginPage from "./components/Auth/LoginPage";
import { useChatStream } from "./hooks/useChatStream";
import { useAuth } from "./context/AuthContext";
import { useToast } from "./context/ToastContext";
import { createConversation, deleteConversation, getConversationDetail, getConversations, getHealth, getHealthRecord, saveHealthRecord } from "./lib/api";
import { EMPTY_PROFILE, PROFILE_FIELDS, normalizeProfile } from "./lib/profile";
import { toThreadMessages } from "./lib/thread";
import { cn } from "./lib/cn";
import { useTheme } from "./lib/theme";


function Workspace() {
  const { user, logout } = useAuth();
  const { showToast } = useToast();
  const { theme, toggle: toggleTheme } = useTheme();
  const role = user?.role || "patient";
  const isClinician = role === "clinician" || role === "admin";
  const [activeTab, setActiveTab] = useState("consultation");
  const [profile, setProfile] = useState(EMPTY_PROFILE);
  const [conversations, setConversations] = useState([]);
  const [conversationId, setConversationId] = useState(null);
  const [mode, setMode] = useState("patient");
  const isPatient = role === "patient";
  const [supportsVision, setSupportsVision] = useState(false);
  const [recentlyUpdated, setRecentlyUpdated] = useState([]);
  const saveTimer = useRef(null);
  const pendingSave = useRef(null);
  const selectRequest = useRef(0);
  const profileRef = useRef(profile);
  profileRef.current = profile;

  // Patients start from their saved health record; clinicians from a blank case.
  const loadRecord = useCallback(async () => {
    if (!isPatient) return EMPTY_PROFILE;
    try {
      const { profile: rec } = await getHealthRecord();
      return normalizeProfile({ ...rec, duration: "" });
    } catch {
      return EMPTY_PROFILE;
    }
  }, [isPatient]);

  useEffect(() => {
    loadRecord().then(setProfile);
  }, [loadRecord]);

  useEffect(() => () => clearTimeout(saveTimer.current), []);

  // A patient's own edits are saved to their record shortly after they stop typing.
  const handleProfileChange = (next) => {
    setProfile(next);
    if (!isPatient) return;
    clearTimeout(saveTimer.current);
    pendingSave.current = next;
    saveTimer.current = setTimeout(flushRecordSave, 800);
  };

  // Saves a typed-but-not-yet-saved edit now, so the server (which treats the
  // saved record as the source of truth for patients) sees it before a turn.
  const flushRecordSave = () => {
    clearTimeout(saveTimer.current);
    const next = pendingSave.current;
    pendingSave.current = null;
    return next
      ? saveHealthRecord(next).catch(() =>
          showToast("Your details could not be saved. Check your connection and try again.", "error")
        )
      : Promise.resolve();
  };

  const refreshConversations = useCallback(() => {
    getConversations()
      .then(setConversations)
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshConversations();
  }, [refreshConversations]);

  const refreshVisionSupport = useCallback(() => {
    getHealth()
      .then((h) => setSupportsVision(Boolean(h.supports_vision)))
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshVisionSupport();
    window.addEventListener("model:changed", refreshVisionSupport);
    return () => window.removeEventListener("model:changed", refreshVisionSupport);
  }, [refreshVisionSupport]);

  useEffect(() => {
    if (activeTab === "consultation") refreshVisionSupport();
  }, [activeTab, refreshVisionSupport]);

  const { messages, isStreaming, error, send, stop, cancel, reset } = useChatStream({
    conversationId,
    onConversationId: (id) => {
      setConversationId(id);
      refreshConversations();
    },
    // The list names a consultation after its first question once it is saved.
    onTurnDone: refreshConversations,
    // Auto-fills the Patient Intake sidebar from fields the backend extracts
    // out of the message the user just sent (age/sex/duration/conditions/meds).
    // Only overwrites keys the extractor actually found.
    // The server sends the whole merged profile after each screened turn.
    onProfileUpdate: (fields) => {
      const prev = profileRef.current;
      const next = normalizeProfile(fields);
      const changed = PROFILE_FIELDS.map((f) => f.key).filter((k) => (prev[k] || "") !== (next[k] || ""));
      setProfile(next);
      if (changed.length) {
        setRecentlyUpdated(changed);
        setTimeout(() => setRecentlyUpdated([]), 4000);
      }
    },
  });

  const handleNewConsultation = async () => {
    // Stop a reply still streaming into the old consultation before loading
    // the new one, so its late events can't touch the new thread or form.
    stop();
    selectRequest.current += 1;
    await flushRecordSave();
    const start = await loadRecord();
    setProfile(start);
    try {
      const { conversation_id } = await createConversation("New Consultation", start);
      setConversationId(conversation_id);
      reset([]);
      refreshConversations();
    } catch {
      setConversationId(null);
      reset([]);
    }
    setActiveTab("consultation");
  };

  const handleDeleteConversation = async (id) => {
    try {
      if (id === conversationId) {
        stop();
        selectRequest.current += 1;
      }
      await deleteConversation(id);
      if (id === conversationId) {
        setConversationId(null);
        reset([]);
      }
      refreshConversations();
    } catch (err) {
      showToast(err.message || "Could not delete the consultation.", "error");
    }
  };

  const handleSelectConversation = async (id) => {
    // Only the latest selection may update the form: a slow response for a
    // conversation the user has already left is dropped.
    const request = ++selectRequest.current;
    setConversationId(id);
    reset([]);
    try {
      await flushRecordSave();
      const [detail, record] = await Promise.all([getConversationDetail(id), loadRecord()]);
      if (request !== selectRequest.current) return;
      // Reopen the consultation where it was left, so it can be read and continued.
      reset(toThreadMessages(detail));
      const snapshot = detail?.patient_profile;
      if (isPatient) {
        // A patient's long-term details come from their current record, never
        // from an old consultation's snapshot; only the visit's duration does.
        setProfile(normalizeProfile({ ...record, duration: snapshot?.duration || "" }));
      } else if (snapshot) {
        setProfile(normalizeProfile(snapshot));
      }
      // An answer still being prepared in the background: check back until it lands.
      let current = detail;
      while (current?.pending) {
        await new Promise((r) => setTimeout(r, 4000));
        if (request !== selectRequest.current) return;
        current = await getConversationDetail(id);
        if (request !== selectRequest.current) return;
        if (!current?.pending) {
          reset(toThreadMessages(current));
          refreshConversations();
        }
      }
    } catch {
      /* keep the current form if the conversation can't be loaded */
    }
  };

  // Patients always use patient mode; the server enforces this too.
  const chatMode = isClinician ? mode : "patient";
  // First-time walkthrough: shown once per user on this browser, replayable
  // from the account menu. It starts on the Consultation page it points at.
  const [tourOpen, setTourOpen] = useState(false);
  useEffect(() => {
    if (user?.username && !tourSeen(user.username)) {
      setActiveTab("consultation");
      setTourOpen(true);
    }
  }, [user?.username]);
  const startTour = () => {
    setActiveTab("consultation");
    setTourOpen(true);
  };
  const closeTour = () => {
    markTourSeen(user?.username);
    setTourOpen(false);
  };

  const visibleTab = tabsFor(role).some((t) => t.key === activeTab) ? activeTab : "consultation";

  const handleSend = async (message, image) => {
    await flushRecordSave();
    send({ message, patientProfile: profile, mode: chatMode, image: supportsVision ? image : undefined });
  };

  const handleSignOut = () => {
    logout();
  };

  return (
    <div className="flex min-h-screen flex-col">
      <Header
        username={user?.username || "User"}
        role={role}
        activeTab={visibleTab}
        onTabChange={setActiveTab}
        onSignOut={handleSignOut}
        onTour={startTour}
        theme={theme}
        onToggleTheme={toggleTheme}
      />

      <div className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-4 px-4 py-5 md:px-6">
        {visibleTab === "consultation" && (
          <div className="flex flex-1 flex-col gap-4 md:flex-row">
            <Sidebar
              profile={profile}
              onProfileChange={handleProfileChange}
              isPatient={isPatient}
              recentlyUpdated={recentlyUpdated}
              sessions={conversations}
              activeSessionId={conversationId}
              onSelectSession={handleSelectConversation}
              onDeleteSession={handleDeleteConversation}
              onNewConsultation={handleNewConsultation}
            />

            <main className="flex h-[calc(100vh-7.5rem)] min-h-[480px] flex-1 flex-col rounded-xl border border-slate-border bg-surface px-3 pb-3 pt-2 md:px-5">
              {isClinician && (
                <div data-tour="answer-style" className="ml-auto flex items-center justify-end gap-2 pt-1 text-xs text-clinical-muted">
                  Answer style
                  <div className="flex rounded-lg bg-slate-bg p-0.5 font-medium">
                    {[
                      { key: "patient", label: "Plain language" },
                      { key: "clinician", label: "Clinical" },
                    ].map((opt) => (
                      <button
                        key={opt.key}
                        type="button"
                        onClick={() => setMode(opt.key)}
                        className={cn(
                          "rounded-md px-2.5 py-1 transition",
                          mode === opt.key ? "bg-surface text-clinical-ink shadow-card" : "text-clinical-muted hover:text-clinical-ink"
                        )}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <ChatThread
                messages={messages}
                isStreaming={isStreaming}
                showInternals={isClinician}
                mode={isPatient ? "patient" : "clinician"}
                onPick={handleSend}
              />

              {error && (
                <p className="mb-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{error}</p>
              )}

              <div data-tour="chat-input" className="mx-auto w-full max-w-3xl">
                <ChatInput
                  onSend={handleSend}
                  onStop={cancel}
                  disabled={isStreaming}
                  isStreaming={isStreaming}
                  supportsVision={supportsVision}
                  placeholder={isPatient ? "Describe how you're feeling, or ask a question…" : "Ask a clinical question or describe a case…"}
                />
              </div>
            </main>
          </div>
        )}

        {visibleTab === "records" && (
          <>
            <MedicalRecords
              sessions={conversations}
              isPatient={isPatient}
              onRecordSaved={(p) => setProfile((prev) => normalizeProfile({ ...p, duration: prev.duration }))}
            />
            {role !== "admin" && (
              <DeleteAccount
                username={user?.username || ""}
                onDeleted={() => {
                  stop();
                  showToast("Your account and data were deleted.", "success");
                  logout();
                }}
              />
            )}
          </>
        )}
        {visibleTab === "prescriptions" && <Prescriptions profile={profile} />}
        {visibleTab === "evidence" && <EvidenceExplorer mode={chatMode} />}
        {visibleTab === "evaluation" && <EvaluationDashboard />}
        {visibleTab === "security" && <AdminConsole />}
      </div>
      {tourOpen && <Tour role={role} onClose={closeTour} />}
    </div>
  );
}

export default function App() {
  const { isAuthenticated, loading } = useAuth();

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-bg text-clinical-muted">
        <Loader2 size={22} className="animate-spin text-clinical-teal" />
      </div>
    );
  }

  if (!isAuthenticated) {
    return <LoginPage />;
  }

  return <Workspace />;
}
