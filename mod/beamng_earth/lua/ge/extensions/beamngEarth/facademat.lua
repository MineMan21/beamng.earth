-- Photo facades (facade-engine, fork addition; server/facades.py, tools/facade_engine): the Material of a tile's facade
-- atlas. A road tile or a far building tile with photo facades carries `facadeMat` {name, texture, credit}: its
-- buildings' shapes name that Material for their photo walls and roofs, so it must exist before they spawn (roads.lua
-- calls ensure when the tile's message comes, its shapes spawn from the queues later), as townsigns.lua's faces.
-- The name is the atlas's content (server: FAC_PREFIX + hash), so the same atlas is one Material wherever it shows; one
-- of an earlier session or extension reload is adopted and pointed at this session's file. Materials are kept for the
-- session (the engine's per-frame cost grows with every Material ever made, deleted ones too: satmat.lua's note).
local M = {}

M.FIELDS = {
  { 'useAnisotropic', '1' },
  { 'roughnessFactor', '0.9' },
  { 'vertColor', '0' },
}
M.FALLBACK_COLOR = '0.62 0.6 0.56 1'   -- the atlas file missing: a plain wall colour, not the engine's orange
M.WARN_AT = 300                         -- a warning in the log once this many have been made (pooling is not built)
M.count = 0

local mats = {}         -- name -> the texture it was made (or adopted) with
local warned = false

local function setTexture(m, texture, seen)
  m:setField('colorMap', 0, texture)
  m:setField('diffuseColor', 0, '1 1 1 1')
  if seen then
    pcall(function() m:flush() end)
    pcall(function() m:reload() end)
  end
end

-- fm: a tile's facadeMat. Returns true when its Material exists (made now or before).
function M.ensure(fm)
  if type(fm) ~= 'table' or type(fm.name) ~= 'string' or fm.name == '' then return false end
  local name, texture = fm.name, fm.texture
  if mats[name] == texture then return true end
  local seen = mats[name] ~= nil
  mats[name] = texture
  local ok = type(texture) == 'string' and FS:fileExists(texture)
  if not ok then log('W', 'beamngEarth', 'photo facade atlas missing: ' .. tostring(texture)) end
  local m = scenetree.findObject(name)
  if m then
    if ok then setTexture(m, texture, seen) end
    return true
  end
  m = createObject('Material')
  m:setField('mapTo', 0, name)
  for _, f in ipairs(M.FIELDS) do m:setField(f[1], 0, f[2]) end
  if ok then setTexture(m, texture, false) else m:setField('diffuseColor', 0, M.FALLBACK_COLOR) end
  m.canSave = false
  m:registerObject(name)
  M.count = M.count + 1
  if M.count >= M.WARN_AT and not warned then
    warned = true
    log('W', 'beamngEarth', 'photo facades: ' .. M.count .. ' atlas Materials made this session')
  end
  return true
end

-- For tests.
function M._reset() mats = {}; M.count = 0; warned = false end

return M
