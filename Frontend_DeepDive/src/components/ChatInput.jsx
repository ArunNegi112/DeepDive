import { useRef } from "react";
import { Paperclip, Send } from "lucide-react";

function ChatInput({
  input,
  setInput,
  handleSend,
  selectedFile,
  setSelectedFile,
}) {
  const fileInputRef = useRef(null);

  const handleUploadClick = () => {
    fileInputRef.current.click();
  };

  const handleFileChange = (e) => {
    const file = e.target.files[0];

    if (!file) return;

    setSelectedFile(file);
  };

  return (
    <div className="w-full max-w-3xl">
      <div className="relative">

        {/* Hidden File Input */}
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          className="hidden"
          accept=".pdf,.doc,.docx,.txt"
        />

        {/* Upload Button */}
        <button
          onClick={handleUploadClick}
          className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-400 hover:text-white"
        >
          <Paperclip size={18} />
        </button>

        {/* Text Input */}
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask DeepDive Anything..."
          className="
            w-full
            rounded-full
            border
            border-zinc-700
            bg-zinc-900
            text-white
            px-4
            py-3
            pl-12
            pr-14
            focus:outline-none
          "
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              handleSend();
            }
          }}
        />

        {/* Send Button */}
        <button
          className="absolute right-4 top-1/2 -translate-y-1/2 text-gray-400 hover:text-white"
          onClick={handleSend}
        >
          <Send size={18} />
        </button>
      </div>

      {/* Show selected file */}
      {selectedFile && (
        <div className="mt-2 text-sm text-gray-300 bg-zinc-800 rounded-lg px-3 py-2 inline-flex items-center gap-2">
           {selectedFile.name}
          <button
            onClick={() => setSelectedFile(null)}
            className="text-red-400 hover:text-red-300"
          >
            ✕
          </button>
        </div>
      )}
    </div>
  );
}

export default ChatInput;