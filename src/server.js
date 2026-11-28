'use strict';

const net = require('net');

/**
 * 简单的 TCP 服务：每来一个连接就把性能报告发过去然后关闭连接。
 *   nc 127.0.0.1 7777
 */
function serveReport(reportText, { port, host }, log) {
  const server = net.createServer((socket) => {
    const peer = `${socket.remoteAddress}:${socket.remotePort}`;
    log(`连接 ${peer}，发送报告`);
    socket.on('error', () => {});
    socket.end(reportText.replace(/\n/g, '\r\n'));
  });
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => resolve(server));
  });
}

module.exports = { serveReport };
