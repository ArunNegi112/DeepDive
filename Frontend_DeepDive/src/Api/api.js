export async function sendMessage(data) {

  return new Promise((resolve) => {

    setTimeout(() => {

      resolve({
        answer:
          " Mock Response\n\nThis is a fake AI response. Once the backend is ready, this response will come from the API.",
      });

    }, 1200);

  });

}