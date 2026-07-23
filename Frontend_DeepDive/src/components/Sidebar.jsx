import NewChatButton from "./NewChat";
import ChatHistory from "./ChatHistory";

function Sidebar({ history, onNewChat }) {
  return (
    <aside className="w-72 h-screen border-r flex flex-col p-4 text-gray-300">

      <h1 className="text-2xl font-bold mb-6">
        DeepDive
      </h1>

      <NewChatButton onClick={onNewChat} />

      <div className="flex-1 overflow-y-auto">
        <ChatHistory history={history} />
      </div>

      <div className="border-t pt-4">
        👤 Profile
      </div>

    </aside>
  );
}

export default Sidebar;