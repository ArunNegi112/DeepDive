import ChatInput from "./ChatInput";

function EmptyState({
  input,
  setInput,
  handleSend,
  selectedFile,
  setSelectedFile,
}) {
  return (
    <div className="flex-1 flex flex-col items-center justify-center px-6">
      <h1 className="text-6xl font-bold text-white mb-4">
        DeepDive
      </h1>

      <p className="text-zinc-400 text-lg mb-10">
        Your AI Research Assistant
      </p>

      <div className="w-full max-w-3xl">
        <ChatInput
          input={input}
          setInput={setInput}
          handleSend={handleSend}
          selectedFile={selectedFile}
          setSelectedFile={setSelectedFile}
        />
      </div>
    </div>
  );
}

export default EmptyState;