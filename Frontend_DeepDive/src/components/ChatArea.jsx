import EmptyState from "./EmptyState";
import ChatInput from "./ChatInput";
import { useState } from "react";
import { sendMessage } from "../Api/api";

function ChatArea({
  messages,
  setMessages,
  threadId,
}) {
  const [input, setInput] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMessage = input;

    setMessages((prev) => [
      ...prev,
      { role: "user", text: userMessage },
      { role: "assistant", text: "" },
    ]);

    setInput("");
    setLoading(true);

    try {
      await sendMessage(
        {
          message: userMessage,
          thread_id: threadId,
          retrieval_strategy: "both",
        },
        (streamedText) => {
          setMessages((prev) => {
            const updated = [...prev];
            updated[updated.length - 1] = {
              role: "assistant",
              text: streamedText,
            };
            return updated;
          });
        }
      );
    } catch (err) {
      console.error(err);

      setMessages((prev) => {
        const updated = [...prev];
        updated[updated.length - 1] = {
          role: "assistant",
          text: "Something went wrong. Please try again.",
        };
        return updated;
      });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="h-screen flex flex-col bg-[#1f1f1f]">

      {messages.length === 0 ? (

        <EmptyState
            input={input}
            setInput={setInput}
            handleSend={handleSend}
            selectedFile={selectedFile}
            setSelectedFile={setSelectedFile}
        />

      ) : (

        <>
          {/* Messages */}
          <div className="flex-1 overflow-y-auto px-6 py-8">

            <div className="max-w-4xl mx-auto space-y-6">

              {messages.map((message, index) => (
                <div
                  key={index}
                  className={`flex ${
                    message.role === "user"
                      ? "justify-end"
                      : "justify-start"
                  }`}
                >
                  <div
                    className={`max-w-[75%] rounded-2xl px-5 py-3 text-white ${
                      message.role === "user"
                        ? "bg-black"
                        : "bg-zinc-800"
                    }`}
                  >
                    {message.text}
                  </div>
                </div>
              ))}

              {loading && (
                <div className="flex justify-start">
                  <div className="bg-zinc-800 text-white rounded-2xl px-5 py-3">
                    Thinking...
                  </div>
                </div>
              )}

            </div>

          </div>

          {/* Bottom Input */}
          <div className="border-t border-zinc-700 p-5">
            <div className="max-w-4xl mx-auto">
              <ChatInput
                input={input}
                setInput={setInput}
                handleSend={handleSend}
                selectedFile={selectedFile}
                setSelectedFile={setSelectedFile}
              />
            </div>
          </div>
        </>

      )}

    </div>
  );
}

export default ChatArea;